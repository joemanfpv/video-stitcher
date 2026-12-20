//! Telling whether the calibration in use differs from its file, so an
//! export can ask before using unsaved changes.

use reco_core::calibration::MatchCalibration;

/// Which parts of a calibration differ, in words, comparing numbers to 6
/// significant digits.
pub fn differences(saved: &MatchCalibration, now: &MatchCalibration) -> Vec<String> {
    fn round(v: serde_json::Value) -> serde_json::Value {
        match v {
            serde_json::Value::Number(n) => match n.as_f64() {
                Some(f) if f != 0.0 && f.is_finite() => {
                    let digits = 5 - f.abs().log10().floor() as i32;
                    let scale = 10f64.powi(digits);
                    serde_json::json!((f * scale).round() / scale)
                }
                _ => serde_json::Value::Number(n),
            },
            serde_json::Value::Array(a) => a.into_iter().map(round).collect(),
            serde_json::Value::Object(o) => o.into_iter().map(|(k, v)| (k, round(v))).collect(),
            other => other,
        }
    }
    let (a, b) = (
        round(serde_json::to_value(saved).unwrap_or_default()),
        round(serde_json::to_value(now).unwrap_or_default()),
    );
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return Vec::new();
    };
    let name = |k: &str| -> String {
        match k {
            "left" | "left_uniforms" => "left lens",
            "right" | "right_uniforms" => "right lens",
            "params" | "layout" => "camera placement",
            "rig_tilt" => "rig tilt",
            "rig_roll" => "rig roll",
            "sync_offset" => "sync offset",
            "blend_width" => "seam blend",
            "lens_correction_amount" => "lens correction",
            "field_roi" => "field mask",
            other => other,
        }
        .to_string()
    };
    let mut out: Vec<String> = b
        .iter()
        .filter(|(k, v)| a.get(*k) != Some(*v))
        .map(|(k, _)| name(k))
        .collect();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use reco_core::calibration::{CameraParams, PlaneLayout};

    fn cal() -> MatchCalibration {
        let cam = CameraParams {
            width: 2688,
            height: 1520,
            fx: 1619.39,
            fy: 1620.45,
            cx: 1420.72,
            cy: 709.034,
            d: [-0.100128, -0.0434794, 0.0620103, -0.0278301],
        };
        MatchCalibration {
            left: cam.clone(),
            right: cam,
            layout: PlaneLayout {
                camera_axis_offset: 0.350849,
                intersect: 0.607337,
                x_ty: -0.0464266,
                x_rz: -0.0485965,
                z_rx: -0.163131,
                x_rx: 0.0,
                z_rz: 0.0,
            },
            rig_tilt: 0.19516,
            rig_roll: -0.2594,
            sync_offset: 0,
            field_roi: None,
            lens_correction_amount: 1.0,
            blend_width: 0.15,
            rig: None,
        }
    }

    #[test]
    fn slider_round_trips_are_not_changes_but_edits_are() {
        let saved = cal();
        let mut now = cal();
        // A slider writes back through f32.
        now.rig_tilt = f64::from(saved.rig_tilt as f32);
        now.blend_width = saved.blend_width;
        assert!(differences(&saved, &now).is_empty());
        now.rig_tilt += 0.01;
        now.left.fx += 3.0;
        let d = differences(&saved, &now);
        assert!(d.contains(&"rig tilt".to_string()), "{d:?}");
        assert!(d.contains(&"left lens".to_string()), "{d:?}");
        assert!(!d.contains(&"right lens".to_string()), "{d:?}");
    }
}
