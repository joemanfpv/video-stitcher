//! Overall image adjustments: brightness, contrast and saturation.
//!
//! Applied in the stitch shader to every pixel of both cameras, after
//! the seam color match, so the preview and the export get the same
//! look without an extra GPU pass. The adjustment works on BT.709 luma
//! and chroma in the video's (gamma-encoded) domain, like a video
//! editor's basic correction:
//!
//! ```text
//! Y'  = (Y - 0.5) * contrast + 0.5 + brightness
//! UV' = UV * saturation
//! ```
//!
//! Hue is unchanged. The result is clamped to the displayable range.

/// Brightness, contrast and saturation for the whole stitched picture.
///
/// [`ImageAdjust::NEUTRAL`] leaves the picture untouched.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ImageAdjust {
    /// Added to luma, in full-scale units: `0.0` = unchanged, `0.1` =
    /// 10% of full white brighter. Valid range `-0.5..=0.5`.
    pub brightness: f32,
    /// Luma scale around mid-grey: `1.0` = unchanged, `1.2` = 20% more
    /// contrast. Valid range `0.0..=3.0`.
    pub contrast: f32,
    /// Chroma scale: `1.0` = unchanged, `0.0` = black and white, `1.3`
    /// = 30% more saturated. Valid range `0.0..=3.0`.
    pub saturation: f32,
}

impl ImageAdjust {
    /// No adjustment.
    pub const NEUTRAL: Self = Self {
        brightness: 0.0,
        contrast: 1.0,
        saturation: 1.0,
    };

    /// Whether this leaves the picture untouched.
    pub fn is_neutral(&self) -> bool {
        *self == Self::NEUTRAL
    }

    /// Check every value is finite and in its valid range.
    ///
    /// # Errors
    /// Returns a description of the first value out of range.
    pub fn validate(&self) -> Result<(), String> {
        let check = |name: &str, v: f32, lo: f32, hi: f32| {
            if v.is_finite() && (lo..=hi).contains(&v) {
                Ok(())
            } else {
                Err(format!("{name} must be between {lo} and {hi}, got {v}"))
            }
        };
        check("brightness", self.brightness, -0.5, 0.5)?;
        check("contrast", self.contrast, 0.0, 3.0)?;
        check("saturation", self.saturation, 0.0, 3.0)
    }

    /// The shader's `adjust` uniform: `(brightness, contrast,
    /// saturation, enabled)`.
    pub(crate) fn to_uniform(self) -> [f32; 4] {
        let enabled = if self.is_neutral() { 0.0 } else { 1.0 };
        [self.brightness, self.contrast, self.saturation, enabled]
    }
}

impl Default for ImageAdjust {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutral_is_default_and_disabled_in_shader() {
        assert!(ImageAdjust::default().is_neutral());
        assert_eq!(ImageAdjust::NEUTRAL.to_uniform()[3], 0.0);
        assert!(ImageAdjust::NEUTRAL.validate().is_ok());
    }

    #[test]
    fn any_change_enables_the_shader_step() {
        let a = ImageAdjust {
            saturation: 1.2,
            ..ImageAdjust::NEUTRAL
        };
        assert_eq!(a.to_uniform(), [0.0, 1.0, 1.2, 1.0]);
    }

    #[test]
    fn validate_rejects_out_of_range_and_nan() {
        let bad = [
            ImageAdjust {
                brightness: 0.6,
                ..ImageAdjust::NEUTRAL
            },
            ImageAdjust {
                contrast: -0.1,
                ..ImageAdjust::NEUTRAL
            },
            ImageAdjust {
                saturation: f32::NAN,
                ..ImageAdjust::NEUTRAL
            },
        ];
        for a in bad {
            assert!(a.validate().is_err(), "{a:?}");
        }
        let edge = ImageAdjust {
            brightness: -0.5,
            contrast: 3.0,
            saturation: 0.0,
        };
        assert!(edge.validate().is_ok());
    }
}
