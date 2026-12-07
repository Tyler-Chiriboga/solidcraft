//! Has a face room to move?
//!
//! Coincident faces are pushed apart before a boolean (see [`crate::coplanar`]). That leaves
//! the result as it was only where the space a face moves through holds nothing of the other
//! body (a cut), or nothing but its material (a join). A [`Clearance`] decides that on the
//! other body's faces: every triangle of its mesh is clipped against that space, so a wall, a
//! rib or a hole anywhere in it is found. Sample points miss what lies between them.
//!
//! A cut's or join's tool grown past the faces it lies on, to keep coincident faces out of its
//! boolean, is asked the same way (in the document's evaluation): it may gain only empty space
//! (a cut) or material (a join).

use std::collections::HashMap;

use solidcraft_geom::{Aabb3, Mesh, Vec3};
use truck_modeling as mt;

use crate::body::Body;
use crate::offset::{Surf, surf_of};

/// How a body's material sits in a region of space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Occupancy {
    /// The region holds none of it.
    Empty,
    /// The region lies wholly in it.
    Full,
    /// A face reaches into the region, or may: no answer.
    Mixed,
}

/// A convex region: the points `p` with `n · p <= d` for every side `(n, d)`, `n` a unit vector
/// pointing out of it.
struct Convex(Vec<(Vec3, f64)>);

impl Convex {
    /// The prism a triangle sweeps when it moves along the unit vector `along` (not in its
    /// plane) from the distance `lo` to `hi`, its sides moved out by `margin` (in, when
    /// negative). `None` for a triangle without area or an empty interval.
    fn swept(tri: [Vec3; 3], along: Vec3, margin: f64, lo: f64, hi: f64) -> Option<Convex> {
        let [a, b, c] = tri;
        let centre = (a + b + c) / 3.0;
        if hi <= lo || !(margin + lo + hi).is_finite() || (b - a).cross(c - a).dot(along).abs() < 1e-300 {
            return None;
        }
        let mut sides = Vec::with_capacity(5);
        for (p, q) in [(a, b), (b, c), (c, a)] {
            let mut out = (q - p).cross(along).normalized()?;
            if out.dot(centre - p) > 0.0 {
                out = -out;
            }
            sides.push((out, out.dot(p) + margin));
        }
        let base = along.dot(a);
        sides.push((along, base + hi));
        sides.push((-along, -(base + lo)));
        Some(Convex(sides))
    }

    fn contains(&self, p: Vec3) -> bool {
        self.0.iter().all(|(n, d)| n.dot(p) <= *d)
    }

    /// Does the triangle reach into the region? Touching its boundary counts.
    fn meets(&self, tri: [Vec3; 3]) -> bool {
        // A side with the whole triangle beyond it settles most triangles at once.
        if self.0.iter().any(|(n, d)| tri.iter().all(|p| n.dot(*p) > *d)) {
            return false;
        }
        // What the sides leave of the triangle, one side after the other.
        let mut left: Vec<Vec3> = tri.to_vec();
        let mut next: Vec<Vec3> = Vec::with_capacity(tri.len() + self.0.len());
        for (n, d) in &self.0 {
            let Some(&last) = left.last() else { return false };
            next.clear();
            let (mut p, mut sp) = (last, n.dot(last) - d);
            for &q in &left {
                let sq = n.dot(q) - d;
                if (sp < 0.0 && sq > 0.0) || (sp > 0.0 && sq < 0.0) {
                    next.push(p + (q - p) * (sp / (sp - sq)));
                }
                if sq <= 0.0 {
                    next.push(q);
                }
                (p, sp) = (q, sq);
            }
            std::mem::swap(&mut left, &mut next);
        }
        !left.is_empty()
    }
}

/// How far a face can stand off its triangles, seen from a region along one direction.
#[derive(Clone, Copy)]
enum Reach {
    /// Not at all: a planar face, a facet of a mesh body.
    Exact,
    /// Sideways only: a wall of straight lines along the direction (a hole drilled along it).
    Sideways,
    /// By the chord error, any way.
    Around,
    /// By the chord error, to one side: a face of a cylinder, a cone or a sphere lies beyond its
    /// triangles seen from the material when it is `convex`, seen from outside when it is not.
    Beyond { convex: bool },
    /// It ends before the region begins or begins past its end (a fillet running into the
    /// plane the region starts from).
    Never,
}

/// A body's faces, for telling how its material sits in the space a face moves through.
pub struct Clearance<'a> {
    body: &'a Body,
    mesh: Mesh,
    /// How far a curved face may stand off its triangles.
    sag: f64,
    tol: f64,
    /// Whether curved faces are judged by their exact bounds (see [`Clearance::with_exact_bounds`]).
    exact: bool,
}

/// Pairs of triangles one question may compare; beyond it there is no answer.
const MAX_PAIRS: usize = 2_000_000;

impl<'a> Clearance<'a> {
    /// `chord`: the chord error of the mesh the body is asked on.
    pub fn new(body: &'a Body, chord: f64) -> Option<Clearance<'a>> {
        let mesh = body.tessellate_with(chord, true).ok()?;
        (!mesh.triangles.is_empty()).then(|| Clearance { body, mesh, sag: 2.0 * chord, tol: (body.size() * 1e-7).max(1e-9), exact: false })
    }

    /// Judge curved faces by their exact bounds where `clear_of_slab` is asked, not by the chord error each way. A B-spline or NURBS
    /// face lies in the hull of its control net, so a face whose net ends before a region begins (a loft's side running out in the
    /// plane the region starts from) can't reach into it, however its triangles stand off it. A face of a sphere or a cylinder
    /// stands off its triangles away from the centre or the axis only, so a triangle that lies clear of the region and leans away
    /// from it is clear (a dome standing on the plane the region starts from). Without this such a face counts as reaching in by
    /// the chord error.
    pub(crate) fn with_exact_bounds(mut self, on: bool) -> Self {
        self.exact = on;
        self
    }

    /// How the body's material sits in the space that `faces` move through when they go along
    /// the unit vector `along` from the distance `lo` to `hi`. `faces`: the triangles of
    /// planar faces square to `along`, each with how far its face reaches past it sideways
    /// (negative: the triangle's sides are drawn in, so that faces lying against them don't
    /// count). `Mixed` as soon as a face of the body reaches into that space.
    pub fn swept(&self, faces: &[([Vec3; 3], f64)], along: Vec3, lo: f64, hi: f64) -> Occupancy {
        self.swept_except(faces, along, lo, hi, &[])
    }

    /// [`Clearance::swept`] with the body's faces `clear` left out: faces shown by other means
    /// not to reach into that space (see [`leaning_away`]). Only what they bound is still asked
    /// about, at points inside the space.
    pub(crate) fn swept_except(&self, faces: &[([Vec3; 3], f64)], along: Vec3, lo: f64, hi: f64, clear: &[u32]) -> Occupancy {
        let Some((first, _)) = faces.first() else { return Occupancy::Mixed };
        let base = along.dot(first[0]);
        // The body's triangles near that space.
        let mut space = Aabb3::EMPTY;
        let mut pad = self.sag;
        for (tri, margin) in faces {
            pad = pad.max(self.sag + margin);
            tri.iter().for_each(|p| [lo - self.sag, hi + self.sag].iter().for_each(|s| space.add(*p + along * *s)));
        }
        let (min, max) = (space.min - Vec3::new(pad, pad, pad), space.max + Vec3::new(pad, pad, pad));
        let outside = |tri: &[Vec3; 3]| {
            let all = |f: &dyn Fn(Vec3) -> bool| tri.iter().all(|p| f(*p));
            all(&|p| p.x < min.x)
                || all(&|p| p.x > max.x)
                || all(&|p| p.y < min.y)
                || all(&|p| p.y > max.y)
                || all(&|p| p.z < min.z)
                || all(&|p| p.z > max.z)
        };
        let mut near: Vec<(u32, [Vec3; 3])> = Vec::new();
        for (t, face) in self.mesh.triangles.iter().zip(&self.mesh.tri_face) {
            let Some(tri) = self.mesh.tri(t) else { return Occupancy::Mixed };
            if !outside(&tri) && !clear.contains(face) {
                near.push((*face, tri));
            }
        }
        if faces.len().saturating_mul(near.len()) > MAX_PAIRS {
            return Occupancy::Mixed;
        }
        let inside = self.mesh.inside_index();
        let mut reach: HashMap<u32, Reach> = HashMap::new();
        let mut all = None;
        for (tri, margin) in faces {
            let prism = |side: f64, end: f64| Convex::swept(*tri, along, margin + side, lo - end, hi + end);
            let probe = (tri[0] + tri[1] + tri[2]) / 3.0 + along * ((lo + hi) * 0.5);
            // A sliver thinner than its margins covers nothing that its neighbours don't.
            let Some(tight) = prism(0.0, 0.0).filter(|p| p.contains(probe)) else { continue };
            let (Some(sideways), Some(around)) = (prism(self.sag, 0.0), prism(self.sag, self.sag)) else { return Occupancy::Mixed };
            // With no face in it, the prism is all material or all empty.
            let here = if inside.contains(probe) { Occupancy::Full } else { Occupancy::Empty };
            let reaches = |(face, t): &(u32, [Vec3; 3])| {
                around.meets(*t)
                    && match *reach.entry(*face).or_insert_with(|| self.reach(*face, along, base + lo, base + hi)) {
                        Reach::Exact => tight.meets(*t),
                        Reach::Sideways => sideways.meets(*t),
                        // Its triangles lie between the prism and the face.
                        Reach::Beyond { convex } if convex == (here == Occupancy::Full) => tight.meets(*t),
                        Reach::Around | Reach::Beyond { .. } => true,
                        Reach::Never => false,
                    }
            };
            if near.iter().any(reaches) {
                return Occupancy::Mixed;
            }
            if all.is_some_and(|seen| seen != here) {
                return Occupancy::Mixed;
            }
            all = Some(here);
        }
        all.unwrap_or(Occupancy::Mixed)
    }

    /// Has the body nothing between the heights `lo` and `hi` above the plane `n · p = d` (`n`
    /// a unit vector), anywhere?
    pub(crate) fn clear_of_slab(&self, n: Vec3, d: f64, lo: f64, hi: f64) -> bool {
        let mut reach: HashMap<u32, Reach> = HashMap::new();
        let mut round: HashMap<u32, Option<Surf>> = HashMap::new();
        self.mesh.triangles.iter().zip(&self.mesh.tri_face).all(|(t, face)| {
            let Some(tri) = self.mesh.tri(t) else { return false };
            // How far the face may stand off its triangle towards larger and towards smaller heights.
            let (up, down) = match *reach.entry(*face).or_insert_with(|| self.reach(*face, n, d + lo, d + hi)) {
                Reach::Never => return true,
                Reach::Around => (self.sag, self.sag),
                Reach::Beyond { .. } => match self.exact.then(|| round.entry(*face).or_insert_with(|| self.round_of(*face))).and_then(|s| s.as_ref())
                {
                    Some(s) => self.bulge(s, (tri[0] + tri[1] + tri[2]) / 3.0, n),
                    None => (self.sag, self.sag),
                },
                Reach::Exact | Reach::Sideways => (0.0, 0.0),
            };
            let heights = tri.map(|p| n.dot(p) - d);
            heights.iter().all(|s| s + up < lo) || heights.iter().all(|s| s - down > hi)
        })
    }

    /// The round surface (sphere, cylinder, cone, torus) a face lies on, if it is one.
    fn round_of(&self, face: u32) -> Option<Surf> {
        let f = self.body.solid.face_iter().nth(face as usize)?;
        surf_of(f, self.tol * 100.0)
    }

    /// How far the surface may stand off a triangle with its centroid at `p`, towards larger and towards smaller heights along `n`: a
    /// sphere or a cylinder lies radially outward from its triangles, within the chord error.
    fn bulge(&self, s: &Surf, p: Vec3, n: Vec3) -> (f64, f64) {
        let radial = match *s {
            Surf::Sphere { c, .. } => p - c,
            Surf::Cylinder { o, a, .. } => (p - o) - a * (p - o).dot(a),
            _ => return (self.sag, self.sag),
        };
        let Some(out) = radial.normalized() else { return (self.sag, self.sag) };
        let lean = out.dot(n);
        (self.sag * lean.max(0.0), self.sag * (-lean).max(0.0))
    }

    /// How the face's triangles stand for it in a region between the heights `lo` and `hi`
    /// along `along` (measured as `along · p`).
    fn reach(&self, face: u32, along: Vec3, lo: f64, hi: f64) -> Reach {
        if self.body.is_mesh() {
            return Reach::Exact;
        }
        crate::guard("face reach", || {
            let Some(f) = self.body.solid.face_iter().nth(face as usize) else { return Ok(Reach::Around) };
            let surface = f.oriented_surface();
            if matches!(surface, mt::Surface::Plane(_)) {
                return Ok(Reach::Exact);
            }
            if self.exact
                && let Some((least, greatest)) = crate::planar_faces::control_net_span(&surface, along)
                && (greatest <= lo || least >= hi)
            {
                return Ok(Reach::Never);
            }
            let round = surf_of(f, self.tol * 100.0);
            // A flat face stored otherwise (a revolve's end: a line swept round its axis) is
            // a plane all the same: its triangles lie in it.
            if matches!(round, Some(Surf::Plane { .. })) {
                return Ok(Reach::Exact);
            }
            let straight = matches!(round, Some(Surf::Cylinder { a, .. }) if a.dot(along).abs() > 1.0 - 1e-12)
                || crate::prism::wall_along(&surface, along, self.tol * 10.0, &mut 262_144);
            Ok(if straight {
                Reach::Sideways
            } else if round.and_then(|s| span(&s, along)).is_some_and(|(s0, s1)| s1 <= lo || s0 >= hi) {
                Reach::Never
            } else if let Some(Surf::Cylinder { convex, .. } | Surf::Cone { convex, .. } | Surf::Sphere { convex, .. }) = round {
                Reach::Beyond { convex }
            } else {
                Reach::Around
            })
        })
        .unwrap_or(Reach::Around)
    }
}

/// The whole extent of a round surface along `along`, where it has one.
fn span(s: &Surf, along: Vec3) -> Option<(f64, f64)> {
    let about = |c: Vec3, r: f64| Some((along.dot(c) - r.abs(), along.dot(c) + r.abs()));
    match *s {
        Surf::Cylinder { o, a, r, .. } if a.dot(along).abs() < 1e-9 => about(o, r),
        Surf::Sphere { c, r, .. } => about(c, r),
        Surf::Torus { o, a, h, r, .. } if a.dot(along).abs() > 1.0 - 1e-12 => about(o + a * h, r),
        _ => None,
    }
}

/// The faces of `body` that stand on an edge lying in the plane `n · p = d` (`n` a unit vector)
/// and rise from it away from every face of `tool` lying in that plane: none of them reaches
/// into the prism those faces sweep along `n`, however far they go. A pocket's walls standing
/// on its floor's outline, upright or leaning out (the cones of a tapered cut's rounded
/// corners), when a tool ends in that floor with the floor's own outline or inside it.
///
/// A mesh can't tell that: such a wall starts on the face's very edge, and its triangles, like
/// the face's, cut the corners of every curve, so that the two overlap by the chord error. It
/// is shown here on the exact curves and surfaces instead. For an edge (a line or an arc) of
/// the face standing on it, and each point `x` of the edge, the line through `x` along the
/// edge (its tangent) has every tool face in the plane on one side, and the face rises from
/// `x` on the other side or on the line itself:
/// - a plane through a line edge leans that way or stands upright;
/// - a cone or a cylinder about an axis along `n` through an arc edge's centre widens upward
///   (narrows, for an arc that curves the other way) or stands upright, and spans no more of
///   the turn about its axis than the arc.
///
/// Every other face counts as reaching in. Its tool faces are bounded by lines and arcs: the
/// side each lies on is found from their end points and whole circles, which reach at least
/// as far as the arcs.
pub(crate) fn leaning_away(body: &Body, tool: &Body, n: Vec3, d: f64) -> Vec<u32> {
    let size = body.size().max(tool.size());
    let tol = (size * 1e-7).max(1e-9) * 100.0;
    crate::guard("faces leaning away from a plane", || Ok(leaning(body, tool, n, d, tol))).unwrap_or_default()
}

/// Do the face `fa` of `a` and the face `fb` of `b`, both lying in the plane `n · p = d`, have
/// one outline: do the points of each one's edges lie on the other's? Their edges must be
/// segments and arcs (sampled, each pinned down by its samples).
pub(crate) fn same_outline(a: &Body, fa: usize, b: &Body, fb: usize, n: Vec3, d: f64) -> bool {
    let size = a.size().max(b.size());
    let tol = (size * 1e-7).max(1e-9) * 100.0;
    crate::guard("one outline", || {
        let Some(frame) = Frame::new(n, d) else { return Ok(false) };
        let edges = |body: &Body, fi: usize| -> Option<(Vec<Shape>, Vec<Vec3>)> {
            let f = body.solid.face_iter().nth(fi)?;
            let (mut shapes, mut points) = (Vec::new(), Vec::new());
            for e in f.edge_iter() {
                let s = shape(&e, &frame, tol)?;
                let pts = samples(&e, 16);
                if pts.iter().any(|p| frame.height(*p).abs() > tol) {
                    return None;
                }
                shapes.push(s);
                points.extend(pts);
            }
            Some((shapes, points))
        };
        let (Some((sa, pa)), Some((sb, pb))) = (edges(a, fa), edges(b, fb)) else { return Ok(false) };
        let on = |shapes: &[Shape], p: Vec3| shapes.iter().any(|s| dist_to(s, &frame, p) <= tol);
        Ok(!pa.is_empty() && !pb.is_empty() && pa.iter().all(|p| on(&sb, *p)) && pb.iter().all(|p| on(&sa, *p)))
    })
    .unwrap_or(false)
}

/// How far `p` lies from the edge `s`.
fn dist_to(s: &Shape, frame: &Frame, p: Vec3) -> f64 {
    match s {
        Shape::Line(a, b) => p.dist_to_segment(*a, *b),
        Shape::Arc { c, r, span } => {
            let w = frame.flat(p - *c);
            let at = |angle: f64| *c + frame.dir(angle) * *r;
            if w.len() > 0.0 && span.holds(frame.angle(w), 0.0) {
                p.dist(at(frame.angle(w)))
            } else {
                p.dist(at(span.start)).min(p.dist(at(span.start + span.sweep)))
            }
        }
    }
}

/// Those of the faces `faces` of `body` whose edges all lie at or above the plane `n · p = d`:
/// planes, and the cones and cylinders [`leaning_away`] takes, then lie there whole.
pub(crate) fn above(body: &Body, faces: &[u32], n: Vec3, d: f64) -> Vec<u32> {
    let tol = (body.size() * 1e-7).max(1e-9) * 100.0;
    crate::guard("faces above a plane", || {
        let all: Vec<&mt::Face> = body.solid.face_iter().collect();
        Ok(faces
            .iter()
            .copied()
            .filter(|i| all.get(*i as usize).is_some_and(|f| f.edge_iter().all(|e| samples(&e, 16).iter().all(|p| n.dot(*p) - d >= -tol))))
            .collect())
    })
    .unwrap_or_default()
}

/// The most faces [`leaning_away`] looks at.
const MAX_LEANING_FACES: usize = 20_000;

fn leaning(body: &Body, tool: &Body, n: Vec3, d: f64, tol: f64) -> Vec<u32> {
    let Some(frame) = Frame::new(n, d) else { return Vec::new() };
    let Some(support) = Support::of(tool, &frame, tol) else { return Vec::new() };
    let faces: Vec<&mt::Face> = body.solid.face_iter().take(MAX_LEANING_FACES + 1).collect();
    if faces.len() > MAX_LEANING_FACES {
        return Vec::new();
    }
    faces.iter().enumerate().filter(|(_, f)| leans_away(f, &frame, &support, tol)).filter_map(|(i, _)| u32::try_from(i).ok()).collect()
}

/// A plane `n · p = d`, with two unit vectors along it for angles about `n`.
struct Frame {
    n: Vec3,
    d: f64,
    e1: Vec3,
    e2: Vec3,
}

impl Frame {
    fn new(n: Vec3, d: f64) -> Option<Frame> {
        let n = n.normalized()?;
        let x = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        let e1 = (x - n * n.dot(x)).normalized()?;
        Some(Frame { n, d, e1, e2: n.cross(e1) })
    }

    fn height(&self, p: Vec3) -> f64 {
        self.n.dot(p) - self.d
    }

    /// `v` without its part along `n`.
    fn flat(&self, v: Vec3) -> Vec3 {
        v - self.n * self.n.dot(v)
    }

    fn angle(&self, v: Vec3) -> f64 {
        v.dot(self.e2).atan2(v.dot(self.e1))
    }

    fn dir(&self, angle: f64) -> Vec3 {
        self.e1 * angle.cos() + self.e2 * angle.sin()
    }
}

/// Angles about a frame's normal, counter-clockwise from `start` by `sweep` (2π: all round).
#[derive(Clone, Copy, Debug)]
struct Span {
    start: f64,
    sweep: f64,
}

impl Span {
    fn whole(&self, slack: f64) -> bool {
        self.sweep >= TAU - slack
    }

    fn holds(&self, angle: f64, slack: f64) -> bool {
        let x = (angle - self.start).rem_euclid(TAU);
        self.whole(slack) || x <= self.sweep + slack || x >= TAU - slack
    }

    /// Does `other` hold all of this span?
    fn within(&self, other: &Span, slack: f64) -> bool {
        if other.whole(slack) {
            return true;
        }
        let mut from = (self.start - other.start).rem_euclid(TAU);
        if from > TAU - slack {
            from -= TAU;
        }
        from >= -slack && from + self.sweep <= other.sweep + slack
    }
}

const TAU: f64 = std::f64::consts::TAU;

/// An edge as a segment, or an arc of a circle in a plane square to a frame's normal.
enum Shape {
    Line(Vec3, Vec3),
    Arc { c: Vec3, r: f64, span: Span },
}

fn samples(e: &mt::Edge, k: u32) -> Vec<Vec3> {
    use mt::{BoundedCurve, ParametricCurve};
    let c = e.curve();
    let (t0, t1) = c.range_tuple();
    (0..=k).map(|i| crate::body::from_p3(c.subs(t0 + (t1 - t0) * f64::from(i) / f64::from(k)))).collect()
}

/// What an edge is, to within `tol`, if it is a segment or such an arc. Its points are sampled:
/// an arc is told by points that all lie on one circle, at angles that turn one way.
fn shape(e: &mt::Edge, frame: &Frame, tol: f64) -> Option<Shape> {
    let pts = samples(e, 16);
    let (a, b) = (*pts.first()?, *pts.last()?);
    if a.dist(b) > tol && pts.iter().all(|p| p.dist_to_segment(a, b) <= tol) {
        return Some(Shape::Line(a, b));
    }
    let h = frame.height(a);
    if pts.iter().any(|p| (frame.height(*p) - h).abs() > tol) {
        return None;
    }
    let (p, q) = (*pts.get(5)?, *pts.get(10)?);
    let (u, v) = (p - a, q - a);
    let w = u.cross(v);
    let den = 2.0 * w.len2();
    if !(den > 1e-300) {
        return None;
    }
    let c = a + (v.cross(w) * u.len2() + w.cross(u) * v.len2()) * (1.0 / den);
    let r = c.dist(a);
    if !(r > tol) || pts.iter().any(|p| (p.dist(c) - r).abs() > tol) {
        return None;
    }
    let angles: Vec<f64> = pts.iter().map(|p| frame.angle(*p - c)).collect();
    let steps: Vec<f64> = angles.windows(2).filter_map(|w| Some((w.get(1)? - w.first()? + PI).rem_euclid(TAU) - PI)).collect();
    let total: f64 = steps.iter().sum();
    let one_way = steps.iter().all(|s| *s >= 0.0) || steps.iter().all(|s| *s <= 0.0);
    if !one_way || !(total.abs() <= TAU + 1e-6) || total.abs() < 1e-9 {
        return None;
    }
    let span = if total > 0.0 { Span { start: *angles.first()?, sweep: total } } else { Span { start: *angles.last()?, sweep: -total } };
    Some(Shape::Arc { c, r, span: Span { start: span.start, sweep: span.sweep.min(TAU) } })
}

const PI: f64 = std::f64::consts::PI;

/// How far a tool's faces in a plane reach in a direction along it: the end points of their
/// edges and the whole circles of their arcs.
struct Support {
    points: Vec<Vec3>,
    circles: Vec<(Vec3, f64)>,
}

impl Support {
    /// `None` without such faces or with an edge that is not a segment or an arc in the plane.
    fn of(tool: &Body, frame: &Frame, tol: f64) -> Option<Support> {
        let mut s = Support { points: Vec::new(), circles: Vec::new() };
        for f in tool.solid.face_iter() {
            let mt::Surface::Plane(pl) = f.oriented_surface() else { continue };
            let m = pl.normal();
            let m = Vec3::new(m.x, m.y, m.z).normalized()?;
            if m.dot(frame.n) < 1.0 - 1e-9 || frame.height(crate::body::from_p3(pl.origin())).abs() > tol {
                continue;
            }
            for e in f.edge_iter() {
                match shape(&e, frame, tol)? {
                    Shape::Line(a, b) if frame.height(a).abs() <= tol && frame.height(b).abs() <= tol => s.points.extend([a, b]),
                    Shape::Arc { c, r, .. } if frame.height(c).abs() <= tol => s.circles.push((c, r)),
                    _ => return None,
                }
            }
        }
        (!s.points.is_empty() || !s.circles.is_empty()).then_some(s)
    }

    /// The farthest the faces reach along `w` (in the plane), measured from `from`.
    fn reach(&self, w: Vec3, from: Vec3) -> f64 {
        let points = self.points.iter().map(|p| w.dot(*p - from));
        let circles = self.circles.iter().map(|(c, r)| w.dot(*c - from) + r * w.len());
        points.chain(circles).fold(f64::NEG_INFINITY, f64::max)
    }

    /// The farthest the faces reach along `s` × the directions from `c` at the angles of
    /// `span`, measured from `c`, the most over the span.
    fn reach_round(&self, frame: &Frame, c: Vec3, span: &Span, s: f64) -> f64 {
        // The most of u(θ) · w over the span, u(θ) the direction at θ.
        let peak = |w: Vec3| {
            let w = frame.flat(w) * s;
            let len = w.len();
            if len < 1e-300 {
                0.0
            } else if span.holds(frame.angle(w), 0.0) {
                len
            } else {
                frame.dir(span.start).dot(w).max(frame.dir(span.start + span.sweep).dot(w))
            }
        };
        let points = self.points.iter().map(|p| peak(*p - c));
        let circles = self.circles.iter().map(|(o, r)| peak(*o - c) + r);
        points.chain(circles).fold(f64::NEG_INFINITY, f64::max)
    }
}

/// Does the face rise from an edge in the frame's plane away from the tool's faces there, as
/// [`leaning_away`] says?
fn leans_away(f: &mt::Face, frame: &Frame, support: &Support, tol: f64) -> bool {
    let shapes: Vec<Option<Shape>> = f.edge_iter().map(|e| shape(&e, frame, tol)).collect();
    let in_plane = |s: &&Option<Shape>| match s {
        Some(Shape::Line(a, b)) => frame.height(*a).abs() <= tol && frame.height(*b).abs() <= tol,
        Some(Shape::Arc { c, .. }) => frame.height(*c).abs() <= tol,
        None => false,
    };
    let feet: Vec<&Option<Shape>> = shapes.iter().filter(in_plane).collect();
    if feet.is_empty() {
        return false;
    }
    let n = frame.n;
    match surf_of(f, tol) {
        Some(Surf::Plane { n: m, d: dm }) => feet.iter().any(|s| {
            let Some(Shape::Line(a, b)) = s else { return false };
            let (Some(t), Some(up)) = ((*b - *a).normalized(), (n - m * m.dot(n)).normalized()) else { return false };
            let Some(side) = t.cross(n).normalized() else { return false };
            // The face's plane holds the edge and climbs from it, by `up`.
            if (m.dot(*a) - dm).abs() > tol || (m.dot(*b) - dm).abs() > tol || up.dot(n) <= 1e-9 {
                return false;
            }
            [side, -side].into_iter().any(|nu| up.dot(nu) >= -1e-12 && support.reach(nu, *a) <= tol)
        }),
        Some(round @ (Surf::Cone { .. } | Surf::Cylinder { .. })) => feet.iter().any(|s| {
            let Some(Shape::Arc { c, r, span }) = s else { return false };
            // The axis, its point in the plane, the radius there and which way it changes upward.
            let (a, o, rate, radius_at) = match round {
                Surf::Cone { v, a, half, .. } => (a, v, half.tan(), None),
                Surf::Cylinder { o, a, r, .. } => (a, o, 0.0, Some(r)),
                _ => return false,
            };
            if a.dot(n).abs() < 1.0 - 1e-9 {
                return false;
            }
            let along = -frame.height(o) / a.dot(n);
            let centre = o + a * along;
            let radius = radius_at.unwrap_or(along * rate);
            if centre.dist(*c) > tol || (radius - r).abs() > tol || !(radius > tol) {
                return false;
            }
            let widens = rate * a.dot(n).signum();
            let slack = tol / r;
            // The face lies within the arc's turn: each of its edges a segment along the axis or an arc about it.
            let within = shapes.iter().all(|s| match s {
                Some(Shape::Line(p, q)) => [*p, *q, (*p + *q) * 0.5].iter().all(|x| {
                    let w = frame.flat(*x - *c);
                    w.len() > tol && span.holds(frame.angle(w), slack)
                }),
                Some(Shape::Arc { c: o2, span: s2, .. }) => frame.flat(*o2 - *c).len() <= tol && s2.within(span, slack),
                None => false,
            });
            within && [1.0, -1.0].into_iter().any(|s: f64| widens * s >= 0.0 && support.reach_round(frame, *c, span, s) <= s * r + tol)
        }),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoolOp, boolean, box_solid, cylinder, fillet};

    fn clearance(body: &Body) -> Clearance<'_> {
        Clearance::new(body, body.size() * 2e-4).unwrap()
    }

    /// The top face of a 200 x 100 x 20 block between x = `x0` and `x1`, y = 10 and 90, as two
    /// triangles with their sides drawn in by 1e-4.
    fn top(x0: f64, x1: f64) -> Vec<([Vec3; 3], f64)> {
        let p = |x: f64, y: f64| Vec3::new(x, y, 20.0);
        vec![([p(x0, 10.0), p(x1, 10.0), p(x1, 90.0)], -1e-4), ([p(x0, 10.0), p(x1, 90.0), p(x0, 90.0)], -1e-4)]
    }

    /// The space over a block's top face is empty and the space under it is material, up to
    /// the smallest thing that stands in it, wherever that is.
    #[test]
    fn the_space_a_face_moves_through_is_empty_or_material_until_something_stands_in_it() {
        let block = box_solid(Vec3::ZERO, Vec3::new(200.0, 100.0, 20.0)).unwrap();
        let c = clearance(&block);
        assert_eq!(c.swept(&top(10.0, 190.0), Vec3::Z, 1e-4, 3.0), Occupancy::Empty);
        assert_eq!(c.swept(&top(10.0, 190.0), -Vec3::Z, 1e-4, 3.0), Occupancy::Full);
        // 25 down is through the bottom face (the block is 20 thick); 210 is past its side x = 200.
        assert_eq!(c.swept(&top(10.0, 190.0), -Vec3::Z, 1e-4, 25.0), Occupancy::Mixed);
        assert_eq!(c.swept(&top(10.0, 210.0), -Vec3::Z, 1e-4, 3.0), Occupancy::Mixed);
        assert_eq!(c.swept(&[], Vec3::Z, 1e-4, 3.0), Occupancy::Mixed);
        assert!(c.clear_of_slab(Vec3::Z, 20.0, 1e-4, 3.0) && !c.clear_of_slab(Vec3::Z, 20.0, -3.0, -1e-4));
        // A pin 0.4 x 0.4 on the top face, at x = 137.3 to 137.7: in the way of what covers it only.
        let pin = box_solid(Vec3::new(137.3, 61.1, 20.0), Vec3::new(137.7, 61.5, 26.0)).unwrap();
        let pinned = boolean(&block, &pin, BoolOp::Union).unwrap().unwrap();
        let c = clearance(&pinned);
        assert_eq!(c.swept(&top(10.0, 190.0), Vec3::Z, 1e-4, 3.0), Occupancy::Mixed);
        assert_eq!(c.swept(&top(10.0, 137.0), Vec3::Z, 1e-4, 3.0), Occupancy::Empty);
        assert!(!c.clear_of_slab(Vec3::Z, 20.0, 1e-4, 3.0) && c.clear_of_slab(Vec3::Z, 20.0, 6.0 + 1e-4, 9.0));
        // A 4 mm hole through the block at x = 60: no material all the way under what covers it.
        let hole = cylinder(Vec3::new(60.0, 50.0, -5.0), Vec3::Z, 2.0, 30.0).unwrap();
        let holed = boolean(&block, &hole, BoolOp::Cut).unwrap().unwrap();
        let c = clearance(&holed);
        assert_eq!(c.swept(&top(10.0, 190.0), -Vec3::Z, 1e-4, 3.0), Occupancy::Mixed);
        assert_eq!(c.swept(&top(70.0, 190.0), -Vec3::Z, 1e-4, 3.0), Occupancy::Full);
    }

    /// Round faces that end in the plane a face lies in leave the space beyond it free: a
    /// hole's wall, a fillet running into the top face. A round face that rises into that space
    /// by less than its chords show does not.
    #[test]
    fn round_faces_ending_at_the_plane_leave_the_space_beyond_it_free() {
        let block = box_solid(Vec3::ZERO, Vec3::new(200.0, 100.0, 20.0)).unwrap();
        let hole = cylinder(Vec3::new(60.0, 50.0, -5.0), Vec3::Z, 8.0, 30.0).unwrap();
        let holed = boolean(&block, &hole, BoolOp::Cut).unwrap().unwrap();
        // The fillet (r = 4) along the edge y = 0 of the top face ends on the line y = 4, z = 20.
        let rounded = fillet(&holed, &[Vec3::new(100.0, 0.0, 20.0)], 4.0).unwrap();
        let c = clearance(&rounded);
        // The top face from x = `x0` to 190 and y = `y0` to 90.
        let rect = |x0: f64, y0: f64| {
            let p = |x: f64, y: f64| Vec3::new(x, y, 20.0);
            vec![([p(x0, y0), p(190.0, y0), p(190.0, 90.0)], -1e-4), ([p(x0, y0), p(190.0, 90.0), p(x0, 90.0)], -1e-4)]
        };
        assert_eq!(c.swept(&rect(10.0, -10.0), Vec3::Z, 1e-4, 3.0), Occupancy::Empty);
        assert!(c.clear_of_slab(Vec3::Z, 20.0, 1e-4, 3.0));
        // Under the top face the fillet is in the way from its tangent line y = 4 down (and no
        // further: its chords lie inside it), the hole from x = 68 down.
        assert_eq!(c.swept(&rect(80.0, 4.0), -Vec3::Z, 1e-4, 3.0), Occupancy::Full);
        assert_eq!(c.swept(&rect(80.0, 3.9), -Vec3::Z, 1e-4, 3.0), Occupancy::Mixed);
        assert_eq!(c.swept(&rect(60.0, 5.0), -Vec3::Z, 1e-4, 3.0), Occupancy::Mixed);
        // A bar lying along x (axis at z = 12): its top ends 0.05 um short of where the space
        // begins (z = 20.0001), then reaches 0.9 um into it.
        for (radius, want) in [(8.00005, Occupancy::Empty), (8.001, Occupancy::Mixed)] {
            let bar = cylinder(Vec3::new(20.0, 50.0, 12.0), Vec3::X, radius, 160.0).unwrap();
            assert_eq!(clearance(&bar).swept(&top(30.0, 150.0), Vec3::Z, 1e-4, 3.0), want, "radius {radius}");
        }
    }
}
