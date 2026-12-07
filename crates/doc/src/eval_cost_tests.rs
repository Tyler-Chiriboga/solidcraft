//! What an evaluation costs after an edit at the end of a large design: the features before
//! the edit are reused, so the edit's cost must not grow with the bodies and imported files
//! the design already holds. A sketch on a fixed plane once moved every body of every placed
//! component into its frame, and every evaluation wrote every imported STEP file out again to
//! fingerprint it, so each sketch command took longer the more parts were inserted.

use std::cell::Cell;
use std::sync::Arc;

use solidcraft_geom::{Plane, Vec2, Vec3};
use solidcraft_kernel as kernel;
use solidcraft_sketch::Sketch;

use crate::*;

/// Work counted on this thread: bodies moved into a component's frame, STEP texts digested.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Counts {
    pub moved: usize,
    pub digested: usize,
    /// Cut and intersection booleans of a feature against a target (one per tool, or per group
    /// of tools joined as one).
    pub cuts: usize,
}

thread_local! {
    static COUNTS: Cell<Counts> = const { Cell::new(Counts { moved: 0, digested: 0, cuts: 0 }) };
    /// Cut a pattern's copies one at a time, as before they were cut in groups: what the
    /// grouped cut is compared with.
    static ONE_BY_ONE: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn one_by_one() -> bool {
    ONE_BY_ONE.with(Cell::get)
}

pub(super) fn count(f: impl FnOnce(&mut Counts)) {
    COUNTS.with(|c| {
        let mut n = c.get();
        f(&mut n);
        c.set(n);
    });
}

/// The work `f` does on this thread.
fn counted(f: impl FnOnce()) -> Counts {
    COUNTS.with(|c| c.set(Counts::default()));
    f();
    COUNTS.with(Cell::get)
}

/// `parts` imported files of two boxes each, every one in its own component placed away from
/// the origin (as inserted parts are).
fn placed_imports(parts: usize) -> Document {
    let mut doc = Document::new("placed imports");
    for i in 0..parts {
        let x = 30.0 * i as f64;
        let a = kernel::box_solid(Vec3::new(x, 0.0, 0.0), Vec3::new(x + 10.0, 10.0, 10.0)).unwrap();
        let b = kernel::box_solid(Vec3::new(x, 20.0, 0.0), Vec3::new(x + 5.0, 25.0, 5.0)).unwrap();
        let step: Arc<str> = kernel::step_export(&[&a, &b], "test").unwrap().into();
        let comp = doc.add_component(Some(&format!("Part {i}")), 0).unwrap();
        let o = doc.occurrences.iter_mut().find(|o| o.component == comp).unwrap();
        o.transform = rigid(Vec3::new(0.0, 0.0, 5.0 * i as f64), Vec3::ZERO, Vec3::Z, 0.05 * i as f64);
        let kind = FeatureKind::Import { file: format!("part{i}.step"), step, components: Vec::new(), skip: Vec::new() };
        let id = doc.add_feature(kind, Some(&format!("Part {i}"))).unwrap();
        doc.feature_mut(id).unwrap().component = comp;
    }
    doc
}

fn line_sketch(plane: PlaneRef, to: Vec2) -> FeatureKind {
    let mut sk = Sketch::new();
    let a = sk.add_point(Vec2::new(0.0, 0.0), None).unwrap();
    let b = sk.add_point(to, None).unwrap();
    sk.add_line_pts(a, b, None).unwrap();
    FeatureKind::Sketch { plane, sketch: sk }
}

#[test]
fn a_sketch_on_a_fixed_plane_costs_the_same_in_a_large_placed_design() {
    let parts = 12;
    let mut doc = placed_imports(parts);
    let mut model = Model::new();
    model.evaluate(&doc);
    assert!(model.results.iter().all(|r| r.error.is_none()), "{:?}", model.results.iter().find(|r| r.error.is_some()));
    assert_eq!(model.state().bodies.len(), parts * 2);

    // A construction plane, then sketches on the origin planes, on an offset of one and on the
    // construction plane, as commands make them one after another: no body is moved and no
    // file digested again.
    let plane = doc.add_feature(FeatureKind::ConstructionPlane { plane: PlaneRef::Origin { name: "XZ".into() } }, Some("Datum")).unwrap();
    assert_eq!(counted(|| model.evaluate(&doc)), Counts::default(), "construction plane");
    assert!(model.result(plane).unwrap().error.is_none());
    let datum = doc.feature(plane).unwrap().name.clone();
    let planes = [
        PlaneRef::Origin { name: "XY".into() },
        PlaneRef::Offset { base: Box::new(PlaneRef::Origin { name: "YZ".into() }), distance: "5 mm".into() },
        PlaneRef::Construction { name: datum.into() },
    ];
    for (k, plane) in planes.into_iter().enumerate() {
        let id = doc.add_feature(line_sketch(plane, Vec2::new(10.0, 1.0 + k as f64)), None).unwrap();
        let work = counted(|| model.evaluate(&doc));
        assert_eq!(work, Counts::default(), "sketch {k}");
        assert_eq!(model.last_recomputed, 1);
        let r = model.result(id).unwrap();
        assert!(r.error.is_none(), "{:?}", r.error);
        assert_eq!(model.state().bodies.len(), parts * 2);
        // Editing the sketch again recomputes it alone, for the same cost.
        if let Ok(sk) = doc.sketch_mut(id)
            && let Some(p) = sk.points.get_mut(1)
        {
            p.pos = Vec2::new(12.0, 2.0);
        }
        let work = counted(|| model.evaluate(&doc));
        assert_eq!(work, Counts::default(), "sketch {k} edited");
        assert_eq!(model.last_recomputed, 1);
    }
}

#[test]
fn a_sketch_on_a_face_still_sees_the_placed_bodies() {
    let parts = 3;
    let mut doc = placed_imports(parts);
    let mut model = Model::new();
    model.evaluate(&doc);
    // A face pick reads the model as the sketch's component sees it: the other components'
    // bodies are moved into its frame, as before.
    let top = Plane::new(Vec3::new(0.0, 0.0, 10.0), Vec3::X, Vec3::Y).unwrap();
    let face = PlaneRef::Face { plane: top, at: Vec3::new(5.0, 5.0, 10.0), name: None, anchor: None };
    doc.add_feature(line_sketch(face, Vec2::new(3.0, 3.0)), None).unwrap();
    let work = counted(|| model.evaluate(&doc));
    assert!(work.moved >= parts * 2 - 2, "{work:?}");
    assert_eq!(work.digested, 0);
}

#[test]
fn an_imported_file_is_fingerprinted_by_its_text() {
    let doc = placed_imports(2);
    let mut model = Model::new();
    let work = counted(|| model.evaluate(&doc));
    assert_eq!(work.digested, 2);
    let fingerprints = |m: &Model| m.results.iter().map(|r| r.fingerprint).collect::<Vec<_>>();
    let before = fingerprints(&model);

    // The same text held by another copy (an undo state, a design opened again): the same
    // fingerprints, and nothing evaluated again.
    let mut copy = doc.clone();
    for f in &mut copy.features {
        if let FeatureKind::Import { step, .. } = &mut f.kind {
            *step = Arc::from(step.to_string());
        }
    }
    let work = counted(|| model.evaluate(&copy));
    assert_eq!(work.digested, 2);
    assert_eq!(fingerprints(&model), before);
    assert_eq!(model.last_recomputed, 0);

    // Other text: that feature and the ones after it are evaluated again.
    let other = kernel::box_solid(Vec3::ZERO, Vec3::new(4.0, 4.0, 4.0)).unwrap();
    let text: Arc<str> = kernel::step_export(&[&other], "test").unwrap().into();
    if let Some(FeatureKind::Import { step, .. }) = copy.features.last_mut().map(|f| &mut f.kind) {
        *step = text;
    }
    let work = counted(|| model.evaluate(&copy));
    assert_eq!(work.digested, 1);
    let after = fingerprints(&model);
    assert_eq!(after.first(), before.first());
    assert_ne!(after.last(), before.last());
    assert_eq!(model.last_recomputed, 1);
    assert_eq!(model.state().bodies.len(), 3);
}

/// A 60 x 50 x 10 plate with `pocket` cut into its top at x 5, y 5 and patterned `nx` by `ny`,
/// `pitch` apart: at a pitch of the pocket's own size the copies touch their neighbours.
fn pocket_grid(pocket: FeatureKind, nx: usize, ny: usize, pitch: f64) -> Document {
    let mut doc = Document::new("pocket grid");
    let plate = FeatureKind::Box {
        corner: point_expr(Vec3::ZERO),
        length: "60".into(),
        width: "50".into(),
        height: "10".into(),
        operation: Operation::NewBody,
    };
    doc.add_feature(plate, Some("Plate")).unwrap();
    doc.add_feature(pocket, Some("Pocket")).unwrap();
    let pattern = PatternKind::Rectangular {
        dir1: Vec3::X.into(),
        count1: nx.to_string().into(),
        spacing1: format!("{pitch} mm").into(),
        dir2: Some(Vec3::Y.into()),
        count2: Some(ny.to_string().into()),
        spacing2: Some(format!("{pitch} mm").into()),
        alignment: Default::default(),
        alignment2: Default::default(),
        reversed: false,
        reversed2: false,
    };
    doc.add_feature(FeatureKind::Pattern { features: vec!["Pocket".into()], pattern, bodies: Vec::new() }, Some("Grid")).unwrap();
    doc
}

fn square_pocket(size: f64) -> FeatureKind {
    // Standing out of the top, so no face of the pocket lies in the plate's top.
    FeatureKind::Box {
        corner: point_expr(Vec3::new(5.0, 5.0, 6.0)),
        length: format!("{size}").into(),
        width: format!("{size}").into(),
        height: "6".into(),
        operation: Operation::Cut,
    }
}

fn round_pocket(radius: f64) -> FeatureKind {
    FeatureKind::Cylinder {
        base: point_expr(Vec3::new(5.0 + radius, 5.0 + radius, 6.0)),
        axis: Vec3::Z.into(),
        radius: format!("{radius}").into(),
        height: "6".into(),
        operation: Operation::Cut,
    }
}

/// What the pattern made: volume, face count, the names of the faces named from exact history
/// (sorted), how many are named from geometry instead (a primitive's side, which has no role,
/// is named by its place in the body's faces), and the cut booleans the evaluation ran.
fn pattern_outcome(doc: &Document, one_by_one: bool) -> (f64, usize, Vec<String>, usize, usize) {
    ONE_BY_ONE.with(|c| c.set(one_by_one));
    let mut model = Model::new();
    let work = counted(|| model.evaluate(doc));
    ONE_BY_ONE.with(|c| c.set(false));
    assert!(model.results.iter().all(|r| r.error.is_none()), "{:?}", model.results.iter().find(|r| r.error.is_some()));
    let bodies = &model.state().bodies;
    assert_eq!(bodies.len(), 1);
    let body = &bodies[0];
    let volume = kernel::measure(&body.body).unwrap().volume;
    let names = crate::naming::face_names(body);
    let mut exact: Vec<String> = (0..names.len()).filter(|i| crate::naming::face_name_exact(body, *i)).map(|i| names[i].clone()).collect();
    exact.sort();
    let inexact = names.len() - exact.len();
    (volume, body.body.face_count(), exact, inexact, work.cuts)
}

/// A pattern of cuts whose copies touch (pockets edge to edge, a Gridfinity baseplate's cells)
/// is cut a group of copies clear of each other at a time: the same result, face for face and
/// name for name, as cutting each copy in turn, for a number of booleans bounded by the groups
/// (four in a grid) instead of growing with the copies.
#[test]
fn a_pattern_of_touching_cuts_is_cut_in_groups_with_the_same_result() {
    // Square pockets share their walls' planes; round ones touch along a line.
    for (what, pocket, pitch, named) in [("square", square_pocket(10.0), 10.0, 11), ("round", round_pocket(4.0), 8.0, 0)] {
        let (nx, ny) = (5, 4);
        let doc = pocket_grid(pocket, nx, ny, pitch);
        let (v1, f1, n1, i1, cuts1) = pattern_outcome(&doc, true);
        let (v, f, n, i, cuts) = pattern_outcome(&doc, false);
        // The seed pocket, then one boolean per copy before; one per group now.
        assert_eq!(cuts1, nx * ny, "{what}");
        assert!(cuts <= 1 + 4, "{what}: {cuts} cuts");
        assert!((v - v1).abs() <= 1e-6 * v1, "{what}: {v} vs {v1}");
        assert_eq!(f, f1, "{what}");
        assert_eq!(n, n1, "{what}");
        assert_eq!(i, i1, "{what}");
        assert!(n.len() >= named, "{what}: {n:?}");
    }
}
