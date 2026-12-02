//! Pentation `b^^^h`, the iteration of tetration, and its two inverses.
//!
//! `b^^^0 = 1` and `b^^^(h+1) = b^^(b^^^h)`. At a whole height from `-2` on
//! this is a tower of tetrations (`-1`, `0`, `1`, `b`, `b^^b`, ...), which
//! every base has.
//!
//! Other heights need the iteration of `z -> b^^z` to be continued, and for a
//! real base above 1 there is one continuation that the function itself
//! selects. There `b^^z` is real and increasing on `(-2, inf)`, falls to
//! minus infinity at `-2` and is 0 at `-1`: it has a fixed point `L` between
//! the two, and that point repels, `lambda = (d/dz) b^^z` at `L` being above
//! 1. The pentation is the regular iteration at `L`,
//!
//! ```text
//! b^^^h = P(c lambda^h),    P(0) = L,  P'(0) = 1,  P(lambda w) = b^^P(w),
//! ```
//!
//! with the Poincare function `P` of the fixed point and the number `c` that
//! has `P(c) = 1`. It is real on the real heights, tends to `L` like
//! `c lambda^h` as the height falls and has the period `2 pi i / ln lambda`.
//! For the base `e` this is the natural pentation of Kouznetsov (2014).
//!
//! The construction uses the tetration only through its values:
//!
//! * `L` is the root of `b^^x - x` in `(-2, -1)`;
//! * the Taylor coefficients of `b^^z` at `L` come from its values on a
//!   circle around `L` of a quarter of the distance to `-2`, where the
//!   coefficient of the order `n` is `4^-n` of the function: the number of
//!   points follows from the precision;
//! * the coefficients of `P` follow from those by the equation of `P`, and
//!   the series is accepted by its defect in that equation, measured with
//!   the tetration itself on a circle;
//! * `c` comes from the backward orbit of `-1` (two steps below 1), and the
//!   same evaluation that returns values must then return `-1` at the height
//!   `-2`;
//! * a value is `P` at a point of its disk, followed by tetrations. A second
//!   orbit beside the first measures how errors grow on the way, and the
//!   pentation is built again with that many more digits.
//!
//! A base that is no real number above 1 has the same definition where it
//! has one (`Orbital`). The tower runs down from the height `-2` as
//! `-1, slog(-1), slog(slog(-1)), ...`, by the super-logarithm of this
//! crate, and where those points come to a fixed point `L` of `b^^z` at a
//! steady rate, `L` repels and the pentation is `P(c lambda^h)` again, with
//! the principal logarithm of the complex `lambda` and `c` from that orbit.
//! For a real base above 1 this is the function above. The singular points
//! and the cuts of the tetration of such a base are not known beforehand, so
//! the circle of the Taylor coefficients is found by trying, and every step
//! has a gate that refuses the base: the orbit must shrink, a secant must
//! find the fixed point where the orbit ended, the fixed point must repel at
//! the rate of the orbit, and the series must satisfy its equation. The
//! bases 0 and 1, the neutral bases and the bases whose orbit the
//! super-logarithm does not make have the tower of the whole heights only.
//!
//! The penta-logarithm `plog(b, z)` is the height of `z`: its backward orbit
//! under the super-logarithm leads into the disk of `P`. The penta-root
//! `proot(z, h)` is the base: found in a bracket of real bases for a real
//! value above 1 at a real height above 0, and by secant steps among the
//! complex bases, from that real one, for a complex value or height. Both
//! are verified by computing the pentation again.

use std::cell::RefCell;

use rug::{float::Constant, float::Special, Complex, Float, Integer};

use crate::{cnum, dispatch, fft, inverse, kneser, kneser_complex, parabolic, regions};
use cnum::DisplayFloat;

/// Decimal digits beyond the requested ones with which a pentation is built.
const GUARD_DIGITS: u64 = 16;

/// The digits of the guard that a result must still have behind it.
const KEPT: u64 = 6;

fn report(message: impl FnOnce() -> String) {
    if cnum::verbose() {
        eprintln!("pen: {}", message());
    }
}

/// `f` without the diagnostics of the tetration: a pentation asks for
/// hundreds of its values.
fn quietly<T>(f: impl FnOnce() -> T) -> T {
    let loud = cnum::verbose();
    if loud {
        cnum::set_quiet(true);
    }
    let value = f();
    if loud {
        cnum::set_quiet(false);
    }
    value
}

fn real(x: &Float, prec: u64) -> Complex {
    Complex::with_val_64(prec, (x, 0))
}

fn distance(a: &Complex, b: &Complex, prec: u64) -> Float {
    cnum::abs(&Complex::with_val_64(prec, a - b), prec)
}

/// A number as a message names it: its real part, and the imaginary one
/// where it has one.
fn shown(z: &Complex) -> String {
    if z.imag().is_zero() {
        format!("{:.12}", DisplayFloat(z.real()))
    } else {
        format!(
            "{:.12} {:.12}",
            DisplayFloat(z.real()),
            DisplayFloat(z.imag())
        )
    }
}

/// The decimal digits of a factor given by its logarithm, at least zero.
fn digits_of(log_factor: &Float) -> Result<u64, String> {
    if !log_factor.is_finite() {
        return Err(
            "pentation: the orbit passes a zero or a singular height of the tetration: \
             its conditioning is not finite"
                .into(),
        );
    }
    let prec = log_factor.prec_64();
    let lost = (log_factor.clone() / Float::with_val_64(prec, 10).ln())
        .ceil()
        .max(&Float::new_64(prec));
    lost.to_integer()
        .and_then(|lost| lost.to_u64())
        .ok_or_else(|| "pentation: the conditioning exceeds the supported precision count".into())
}

/// The digits to work with when `lost` of them go to the conditioning, or
/// `None` when `work` digits are enough.
fn more_digits(digits: u64, lost: u64, work: u64) -> Result<Option<u64>, String> {
    let overflow = "pentation: the conditioning exceeds the supported precision count";
    let needed = digits.checked_add(lost).ok_or(overflow)?;
    if needed.checked_add(KEPT).ok_or(overflow)? <= work {
        return Ok(None);
    }
    Ok(Some(needed.checked_add(GUARD_DIGITS).ok_or(overflow)?))
}

/// The bits of a returned value: more than `prec` only where the inputs
/// read at `prec` bits cannot carry the requested digits.
fn output_precision(prec: u64, digits: u64, lost: u64) -> Result<u64, String> {
    if lost <= 12 {
        return Ok(prec);
    }
    let needed = digits
        .checked_add(lost)
        .ok_or("pentation: the conditioning exceeds the supported precision count")?;
    Ok(prec.max(cnum::checked_digits_to_bits(needed)?))
}

/// The digits that the place of the fixed point costs: `b^^x` has its
/// logarithmic singularity `b^-2` or so beside it for a large base, and
/// the point lies `ln b` or so from `-1`, where the orbit of 1 passes, for
/// a base next to 1. An estimate: it sets the digits that a pentation
/// starts with, and the measured loss decides whether they were enough.
fn reserve(base: &Float, prec: u64) -> Result<u64, String> {
    let rate = Float::with_val_64(prec, base.ln_ref());
    let decade = Float::with_val_64(prec, 10).ln();
    let far = Float::with_val_64(prec, &rate * 2u32) / &decade;
    let near = -Float::with_val_64(prec, rate.ln_ref()) / decade;
    far.max(&near)
        .max(&Float::new_64(prec))
        .ceil()
        .to_integer()
        .and_then(|digits| digits.to_u64())
        .ok_or_else(|| "pentation: the base is too large or too close to 1".into())
}

/// The digits to build a pentation of the base with, for `digits` of them
/// in its values.
fn first_digits(base: &Float, digits: u64) -> Result<u64, String> {
    digits
        .checked_add(GUARD_DIGITS)
        .and_then(|sum| sum.checked_add(reserve(base, base.prec_64()).ok()?))
        .ok_or_else(|| "pentation: precision count overflow".into())
}

/// The base with `bits` bits. A base that is `e^(1/e)` for a result of
/// `digits` digits is that number, not its rounding, and is computed anew:
/// with zeros behind its bits it would be another base, and one of those
/// that regular iteration reaches slowest.
fn widened(b: &Complex, bits: u64, digits: u64) -> Result<Complex, String> {
    if parabolic::is_eta(b, digits) {
        return Ok(real(&parabolic::eta(bits)?, bits));
    }
    Ok(Complex::with_val_64(bits, b))
}

/// The base of a regular pentation: a real number above 1.
fn real_base(b: &Complex) -> Option<&Float> {
    (b.imag().is_zero() && *b.real() > 1).then(|| b.real())
}

fn whole(z: &Complex) -> bool {
    z.imag().is_zero() && z.real().is_integer()
}

/// The tetration `z -> b^^z` of one real base above 1, to `digits` digits.
/// Above `e^(1/e)` the theta mapping is solved once, with `spare` digits
/// more for the heights next to `-2`, and evaluated at every height, as
/// `kneser::eval_kneser` does; the other bases cost little a value and go
/// through the dispatcher.
struct Tower {
    base: Complex,
    prec: u64,
    digits: u64,
    solved: Option<RefCell<kneser::KneserState>>,
}

impl Tower {
    fn new(base: &Float, prec: u64, digits: u64, spare: u64) -> Result<Tower, String> {
        cnum::require_precision(prec, digits)?;
        let b = real(base, prec);
        let theta =
            *base > cnum::eta_upper(prec) && !parabolic::is_eta(&b, digits) && !cnum::cauchy_only();
        let solved = if theta {
            let internal = digits
                .checked_add(spare)
                .ok_or("pentation: precision count overflow")?;
            let bits = prec.max(cnum::checked_digits_to_bits(internal)?);
            match kneser::setup_kneser(&Complex::with_val_64(bits, &b), bits, internal) {
                Ok(state) => Some(RefCell::new(state)),
                Err(error) => {
                    report(|| {
                        format!("theta mapping unavailable ({error}); every value is dispatched")
                    });
                    None
                }
            }
        } else {
            None
        };
        Ok(Tower {
            base: b,
            prec,
            digits,
            solved,
        })
    }

    /// `b^^z`. Without `relative` a value below 1 is needed to the absolute
    /// accuracy of a number of the size 1: it is the height of the next
    /// tetration, which a zero of this one does not make a singular point.
    fn value(&self, z: &Complex, relative: bool) -> Result<Complex, String> {
        let Some(solved) = self.solved.as_ref().filter(|_| !whole(z)) else {
            let value = quietly(|| dispatch::tetrate(&self.base, z, self.prec, self.digits))?;
            return Ok(Complex::with_val_64(self.prec, value));
        };
        loop {
            let (value, _, mut log_amplification) = solved.borrow().evaluate(z)?;
            let size = cnum::abs(&value, self.prec);
            if !relative && size < 1 && log_amplification.is_finite() {
                log_amplification = (log_amplification + size.ln()).max(&Float::new_64(self.prec));
            }
            let lost = digits_of(&log_amplification)?;
            let needed = self
                .digits
                .checked_add(lost)
                .and_then(|sum| sum.checked_add(3))
                .ok_or("pentation: the conditioning exceeds the supported precision count")?;
            if needed <= solved.borrow().digits {
                return Ok(Complex::with_val_64(self.prec, value));
            }
            report(|| format!("tetration refined to {} internal digits", needed + 3));
            let refined = solved.borrow().refine(needed + 3)?;
            solved.replace(refined);
        }
    }

    fn real_value(&self, x: &Float) -> Result<Float, String> {
        let value = self.value(&real(x, self.prec), true)?;
        Ok(Float::with_val_64(self.prec, value.real()))
    }
}

/// The root of an increasing function between `low` and `high`, given with
/// its negative and its positive value there: regula falsi with the Illinois
/// correction, and a bisection wherever two steps have not halved the
/// bracket. It ends when the bracket is `floor` times its place wide, or
/// cannot shrink.
fn root(
    f: &mut dyn FnMut(&Float) -> Result<Float, String>,
    mut low: (Float, Float),
    mut high: (Float, Float),
    floor: &Float,
    prec: u64,
) -> Result<Float, String> {
    let mut side = 0i8;
    let mut earlier = Float::with_val_64(prec, &high.0 - &low.0) * 4u32;
    let mut halve = false;
    loop {
        let width = Float::with_val_64(prec, &high.0 - &low.0);
        let place = Float::with_val_64(prec, low.0.abs_ref()).max(&high.0.clone().abs());
        let middle = Float::with_val_64(prec, &low.0 + &high.0) / 2u32;
        let done = width <= Float::with_val_64(prec, &place * floor);
        let mut x = if halve {
            middle.clone()
        } else {
            Float::with_val_64(prec, &low.0 * &high.1 - &high.0 * &low.1)
                / Float::with_val_64(prec, &high.1 - &low.1)
        };
        if !(x > low.0 && x < high.0) {
            x = middle;
        }
        if done || !(x > low.0 && x < high.0) {
            let nearer = low.1.clone().abs() <= high.1;
            return Ok(if nearer { low.0 } else { high.0 });
        }
        let value = f(&x)?;
        if value.is_zero() {
            return Ok(x);
        }
        if value > 0 {
            high = (x, value);
            if side == 1 {
                low.1 /= 2u32;
            }
            side = 1;
        } else {
            low = (x, value);
            if side == -1 {
                high.1 /= 2u32;
            }
            side = -1;
        }
        // Two steps that left more than half of the bracket: halve it.
        halve = Float::with_val_64(prec, &high.0 - &low.0) * 2u32 > earlier;
        earlier = width;
    }
}

/// The fixed point of `x -> b^^x` between `-2` and `-1`.
fn fixed_point(tower: &Tower) -> Result<Float, String> {
    let prec = tower.prec;
    let mut defect = |x: &Float| -> Result<Float, String> { Ok(tower.real_value(x)? - x) };
    // b^^x - x is 1 at -1 and falls to minus infinity at -2.
    let mut high = (Float::with_val_64(prec, -1), Float::with_val_64(prec, 1));
    let mut gap = Float::with_val_64(prec, 1);
    let low = loop {
        gap >>= 1u32;
        let x = Float::with_val_64(prec, &gap - 2u32);
        if x <= -2 {
            return Err(
                "pentation: the fixed point of b^^x lies closer to -2 than the precision resolves"
                    .into(),
            );
        }
        let value = defect(&x)?;
        if value.is_zero() {
            return Ok(x);
        }
        if value < 0 {
            break (x, value);
        }
        high = (x, value);
    };
    let floor = cnum::epsilon(tower.digits + 2, prec);
    root(&mut defect, low, high, &floor, prec)
}

/// The Taylor coefficients of `b^^z` at `centre` from its values on the
/// circle of the radius `radius` around it. The function is analytic up to
/// four times that radius: the coefficient of the order `n` is `4^-n` of it
/// on the circle, and `prec/2 + 16` points leave what they fold onto the
/// lower orders below the precision.
fn taylor(tower: &Tower, centre: &Float, radius: &Float) -> Result<Vec<Float>, String> {
    let prec = tower.prec;
    let count = usize::try_from(prec / 2 + 16)
        .ok()
        .and_then(usize::checked_next_power_of_two)
        .ok_or("pentation: the precision is not addressable")?;
    cnum::check_complex_storage(count as u128, prec)?;
    let half = count / 2;
    let pi = Float::with_val_64(prec, Constant::Pi);
    // The values below the real axis are the conjugates of those above.
    let mut samples = Vec::with_capacity(count);
    for j in 0..=half {
        let point = if j == 0 {
            real(&Float::with_val_64(prec, centre + radius), prec)
        } else if j == half {
            real(&Float::with_val_64(prec, centre - radius), prec)
        } else {
            let angle =
                Float::with_val_64(prec, &pi * 2u32) * Integer::from(j) / Integer::from(count);
            let (sin, cos) = angle.sin_cos(Float::new_64(prec));
            Complex::with_val_64(
                prec,
                (
                    Float::with_val_64(prec, centre + cos * radius),
                    sin * radius,
                ),
            )
        };
        samples.push(tower.value(&point, true)?);
    }
    for j in half + 1..count {
        let mirrored = Complex::with_val_64(prec, samples[count - j].conj_ref());
        samples.push(mirrored);
    }
    fft::fft(&mut samples, prec, false);
    let mut scale = Float::with_val_64(prec, 1) / Integer::from(count);
    let mut coefficients = Vec::with_capacity(count);
    for sample in &samples {
        coefficients.push(Float::with_val_64(prec, sample.real() * &scale));
        scale /= radius;
    }
    Ok(coefficients)
}

/// The coefficients `p_1 = 1, p_2, ...` of `P(w) - L` from the Taylor
/// coefficients of `b^^(L + t)`, the first of which is `lambda`:
/// `P(lambda w) = b^^P(w)` gives
/// `p_n (lambda^n - lambda) = sum_{k=2..n} taylor[k] [w^n] (P - L)^k`.
/// The series ends with two terms in a row that are `2^-(prec+16)` of the
/// first one on the circle of the radius `disk`.
fn poincare(taylor: &[Float], disk: &Float, prec: u64) -> Result<Vec<Float>, String> {
    let lambda = &taylor[1];
    let bits = usize::try_from(prec).map_err(|_| "pentation: the precision is not addressable")?;
    let small = Float::with_val_64(prec, disk) >> (bits + 16);
    let mut series = vec![Float::new_64(prec), Float::with_val_64(prec, 1)];
    // powers[k - 2][n - k] is the coefficient of w^n in (P - L)^k.
    let mut powers: Vec<Vec<Float>> = Vec::new();
    let mut scale = Float::with_val_64(prec, disk);
    let mut multiplier = lambda.clone();
    let mut below = 0u32;
    for n in 2..taylor.len() {
        powers.push(Vec::new());
        let mut sum = Float::new_64(prec);
        for k in 2..=n {
            let mut entry = Float::new_64(prec);
            for i in k - 1..n {
                let lower = if k == 2 {
                    &series[i]
                } else {
                    &powers[k - 3][i + 1 - k]
                };
                entry += Float::with_val_64(prec, lower * &series[n - i]);
            }
            sum += Float::with_val_64(prec, &taylor[k] * &entry);
            powers[k - 2].push(entry);
        }
        multiplier *= lambda;
        scale *= disk;
        let coefficient = sum / Float::with_val_64(prec, &multiplier - lambda);
        if !coefficient.is_finite() {
            return Err("pentation: the series at the fixed point is not finite".into());
        }
        let term = Float::with_val_64(prec, coefficient.abs_ref()) * &scale;
        series.push(coefficient);
        below = if term <= small { below + 1 } else { 0 };
        if below == 2 {
            break;
        }
    }
    Ok(series)
}

/// What a chain of tetrations gives, with the logarithms of two factors:
/// the one by which a relative error of the start has grown in the relative
/// error of the value, and the largest one by which an error made anywhere
/// on the way has, the count of the steps included.
struct Climbed {
    value: Complex,
    from_start: Float,
    worst: Float,
}

/// `steps` tetrations on top of `start`; `tetrate` is told which of them is
/// the last. A second orbit, begun beside the first by half of the working
/// bits, measures the growth of errors: those of a value on the way count
/// against the larger of the value and 1 (it is the height of the next
/// tetration), those of the last against the value. A value that repeats
/// exactly ends the count of whole periods; `whole_base` tells that the
/// base is a whole number that is not negative: its tower at a whole height
/// is a whole number, and is rounded to it.
fn climb(
    tetrate: &dyn Fn(&Complex, bool) -> Result<Complex, String>,
    start: &Complex,
    steps: &Integer,
    whole_base: bool,
    prec: u64,
) -> Result<Climbed, String> {
    let shift =
        usize::try_from(prec / 2).map_err(|_| "pentation: the precision is not addressable")?;
    let nudge = Float::with_val_64(prec, 1) >> shift;
    let aside = |z: &Complex| {
        if cnum::is_zero(z) {
            real(&nudge, prec)
        } else {
            Complex::with_val_64(prec, z * (nudge.clone() + 1u32))
        }
    };
    let height = |z: &Complex| cnum::abs(z, prec).max(&Float::with_val_64(prec, 1));
    let bits = usize::try_from(prec).map_err(|_| "pentation: the precision is not addressable")?;
    let exact_below = Float::with_val_64(prec, 1) << (bits - 8);
    let mut z = start.clone();
    let mut twin = Some(aside(&z));
    let mut growth = Float::new_64(prec);
    let mut lowest = Float::new_64(prec);
    let mut from_start = Some(Float::new_64(prec));
    let mut done = Integer::new();
    let mut recurrence = cnum::Recurrence::<()>::new();
    while done < *steps {
        let last = Integer::from(&done + 1u32) == *steps;
        let mut next = tetrate(&z, last).map_err(|error| {
            format!(
                "pentation: tetration {} of {steps} on the way: {error}",
                Integer::from(&done + 1u32)
            )
        })?;
        let exact = whole_base
            && whole(&z)
            && next.imag().is_zero()
            && Float::with_val_64(prec, next.real().abs_ref()) < exact_below;
        if exact {
            // A tower of whole numbers is a whole number: nothing is lost.
            next = real(&next.real().clone().round(), prec);
            growth = Float::new_64(prec);
            lowest = Float::new_64(prec);
            from_start = None;
            twin = Some(aside(&next));
        } else if let Some(beside) = twin.take() {
            let image = tetrate(&beside, last).map_err(|error| {
                format!(
                    "pentation: the value lies at the end of the range of the numbers ({error})"
                )
            })?;
            let gap = distance(&image, &next, prec);
            if gap.is_zero() {
                // The orbit has forgotten where it came from.
                growth = Float::new_64(prec);
                lowest = Float::new_64(prec);
                from_start = None;
                twin = Some(aside(&next));
            } else {
                let size = if last {
                    cnum::abs(&next, prec)
                } else {
                    height(&next)
                };
                if size.is_zero() {
                    return Err(
                        "pentation: the value is a zero of the tetration at this precision".into(),
                    );
                }
                let before = distance(&beside, &z, prec) / height(&z);
                let step = (gap / size).ln() - before.ln();
                growth += &step;
                lowest = lowest.min(&growth);
                if let Some(total) = from_start.as_mut() {
                    *total += &step;
                }
                twin = Some(image);
            }
        }
        z = next;
        done += 1;
        if let Some((period, ())) = recurrence.step(&z, || ()) {
            // The orbit repeats exactly: whole periods change nothing.
            let rest = Integer::from(steps - &done);
            let skipped = Integer::from(&rest / &period) * &period;
            if !skipped.is_zero() {
                done += skipped;
                recurrence.reset();
                twin = None;
            }
        }
    }
    let count = Float::with_val_64(prec, Integer::from(steps + 1u32)).ln();
    let worst = Float::with_val_64(prec, &growth - &lowest) + count;
    Ok(Climbed {
        value: z,
        from_start: from_start.unwrap_or_else(|| Float::with_val_64(prec, Special::NegInfinity)),
        worst,
    })
}

/// The steps in a row that the backward orbit of a complex value may take
/// without coming closer to the fixed point than it has been.
const PATIENCE: u32 = 8;

/// The regular iteration of `z -> b^^z` at its real fixed point.
struct Regular {
    tower: Tower,
    prec: u64,
    digits: u64,
    /// The fixed point `L`.
    fixed: Float,
    lambda: Float,
    /// `ln lambda`.
    rate: Float,
    /// `p_1 = 1, p_2, ...`; the entry 0 is not used.
    series: Vec<Float>,
    /// The radius up to which the series is used.
    disk: Float,
    /// `c`: `P(c) = 1`.
    unit: Float,
    /// The logarithm of the factor by which the relative error of `c`
    /// exceeds that of the tetration.
    unit_loss: Float,
}

impl Regular {
    fn new(base: &Float, prec: u64, digits: u64) -> Result<Regular, String> {
        // The points beside the fixed point are told from it, and from -2,
        // with the digits that its place costs.
        let spare = reserve(base, prec)?;
        let placed = digits
            .checked_add(spare)
            .ok_or("pentation: precision count overflow")?;
        let prec = prec.max(cnum::checked_digits_to_bits(placed)?);
        let tower = Tower::new(base, prec, digits, spare)?;
        let fixed = fixed_point(&tower)?;
        // The series of b^^z at L reaches the logarithmic singularity at -2.
        let radius = Float::with_val_64(prec, &fixed + 2u32) / 4u32;
        let taylor = taylor(&tower, &fixed, &radius)?;
        let lambda = taylor[1].clone();
        if !(lambda.is_finite() && lambda > 1) {
            return Err(format!(
                "pentation: the fixed point {:.12} of b^^x does not repel (slope {:.6})",
                DisplayFloat(&fixed),
                DisplayFloat(&lambda)
            ));
        }
        // The series of P reaches lambda times as far, or nearly: an eighth of that.
        let disk = Float::with_val_64(prec, &lambda * &radius) / 2u32;
        let series = poincare(&taylor, &disk, prec)?;
        report(|| {
            format!(
                "base {:.12}: fixed point {:.20}, multiplier {:.20}, {} Taylor coefficients, {} terms of the Poincare series",
                DisplayFloat(base),
                DisplayFloat(&fixed),
                DisplayFloat(&lambda),
                taylor.len(),
                series.len() - 1
            )
        });
        let mut state = Regular {
            tower,
            prec,
            digits,
            fixed,
            rate: lambda.clone().ln(),
            lambda,
            series,
            disk,
            unit: Float::with_val_64(prec, 1),
            unit_loss: Float::new_64(prec),
        };
        state.settle()?;
        state.normalize()?;
        Ok(state)
    }

    fn tolerance(&self, margin: u64) -> Float {
        cnum::epsilon(self.digits.saturating_sub(margin).max(1), self.prec)
    }

    /// `P(w)` and `P'(w)`.
    fn poincare(&self, w: &Complex) -> (Complex, Complex) {
        let prec = self.prec;
        let mut value = Complex::new_64(prec);
        let mut slope = Complex::new_64(prec);
        for coefficient in self.series[1..].iter().rev() {
            slope = Complex::with_val_64(prec, &slope * w) + &value;
            value = Complex::with_val_64(prec, &value * w) + coefficient;
        }
        let slope = Complex::with_val_64(prec, &slope * w) + &value;
        let value = Complex::with_val_64(prec, &value * w) + &self.fixed;
        (value, slope)
    }

    /// The largest defect of `P(lambda w) = b^^P(w)` at eight points of the
    /// circle that `lambda` takes onto the rim of the disk.
    fn defect(&self) -> Result<Float, String> {
        let prec = self.prec;
        let pi = Float::with_val_64(prec, Constant::Pi);
        let inner = Float::with_val_64(prec, &self.disk / &self.lambda);
        let mut worst = Float::new_64(prec);
        for j in 0..8u32 {
            let angle = Float::with_val_64(prec, &pi * (2 * j + 1)) / 16u32;
            let (sin, cos) = angle.sin_cos(Float::new_64(prec));
            let w = Complex::with_val_64(prec, (cos * &inner, sin * &inner));
            let (below, _) = self.poincare(&w);
            let (above, _) = self.poincare(&Complex::with_val_64(prec, &w * &self.lambda));
            let image = self.tower.value(&below, true)?;
            worst = worst.max(&distance(&above, &image, prec));
        }
        Ok(worst)
    }

    /// Accepts the series by its defect, on a smaller disk where the first
    /// one leaves too much.
    fn settle(&mut self) -> Result<(), String> {
        let allowed = self.tolerance(2) * 2u32;
        let mut last: Option<Float> = None;
        loop {
            let defect = self.defect()?;
            report(|| {
                format!(
                    "series defect {:.3e} on the disk {:.6e} (allowed {:.3e})",
                    DisplayFloat(&defect),
                    DisplayFloat(&self.disk),
                    DisplayFloat(&allowed)
                )
            });
            if defect <= allowed {
                return Ok(());
            }
            // A defect that half the radius does not halve is not one of the series.
            if !defect.is_finite()
                || last
                    .as_ref()
                    .is_some_and(|last| defect.clone() * 2u32 > *last)
            {
                return Err(format!(
                    "pentation: the series at the fixed point {:.12} of b^^x keeps the defect {:.3e} \
                     (allowed {:.3e})",
                    DisplayFloat(&self.fixed),
                    DisplayFloat(&defect),
                    DisplayFloat(&allowed)
                ));
            }
            last = Some(defect);
            self.disk /= 2u32;
        }
    }

    /// The real `x > -2` with `b^^x = y`.
    fn below(&self, y: &Float) -> Result<Float, String> {
        let prec = self.prec;
        let ln_b = Float::with_val_64(prec, self.tower.base.real().ln_ref());
        let mut value = Float::with_val_64(prec, y);
        let mut shift = Integer::new();
        while value > 1 {
            let next = Float::with_val_64(prec, value.ln_ref()) / &ln_b;
            if next >= value {
                return Err(format!(
                    "pentation: b^^x stays below {:.12}: it has no height there",
                    DisplayFloat(&value)
                ));
            }
            value = next;
            shift += 1;
        }
        if value <= 0 {
            value = (value * &ln_b).exp();
            shift -= 1;
            if value.is_zero() {
                return Err(
                    "pentation: the value lies too far below zero for its height to be told from -2"
                        .into(),
                );
            }
        }
        // 0 < value <= 1: the height lies in (-1, 0].
        let reduced = if value == 1 {
            Float::new_64(prec)
        } else {
            let low = (
                Float::with_val_64(prec, -1),
                Float::with_val_64(prec, -&value),
            );
            let high = (Float::new_64(prec), Float::with_val_64(prec, 1u32 - &value));
            let floor = cnum::epsilon(self.digits + 2, prec);
            let mut defect =
                |x: &Float| -> Result<Float, String> { Ok(self.tower.real_value(x)? - &value) };
            root(&mut defect, low, high, &floor, prec)?
        };
        Ok(reduced + shift)
    }

    /// The `w` in the disk with `P(w) = y`, for a `y` half a disk from `L`.
    fn invert(&self, y: &Complex) -> Result<Complex, String> {
        let prec = self.prec;
        let mut w = Complex::with_val_64(prec, y - &self.fixed);
        let mut last: Option<Float> = None;
        loop {
            let (value, slope) = self.poincare(&w);
            if cnum::is_zero(&slope) {
                return Err("pentation: the series at the fixed point is not one-to-one".into());
            }
            let step = Complex::with_val_64(prec, &value - y) / slope;
            let size = cnum::abs(&step, prec);
            if size.is_zero() || last.as_ref().is_some_and(|last| size >= *last) {
                return Ok(w);
            }
            w -= step;
            if cnum::abs(&w, prec) > self.disk {
                return Err("pentation: the series at the fixed point is not one-to-one".into());
            }
            last = Some(size);
        }
    }

    /// The Schroder coordinate of `z` as `(t, steps, loss)`: it is
    /// `t lambda^steps`, where `t` is the coordinate of the point of the
    /// backward orbit of `z` that lies in the disk, and `loss` the logarithm
    /// of the factor by which the relative error of `t` exceeds that of the
    /// point.
    fn coordinate(&self, z: &Complex) -> Result<(Complex, Integer, Float), String> {
        let prec = self.prec;
        let centre = real(&self.fixed, prec);
        let near = Float::with_val_64(prec, &self.disk / 2u32);
        let mut y = Complex::with_val_64(prec, z);
        let mut steps = Integer::new();
        let mut off = distance(&y, &centre, prec);
        let mut least = off.clone();
        let mut astray = 0u32;
        while off > near {
            let on_axis = y.imag().is_zero();
            let next = if on_axis {
                real(&self.below(y.real())?, prec)
            } else {
                let height = quietly(|| inverse::slog(&self.tower.base, &y, prec, self.digits))
                    .map_err(|error| format!("pentation: backward orbit: {error}"))?;
                Complex::with_val_64(prec, height)
            };
            let closer = distance(&next, &centre, prec);
            if closer < least {
                least = closer.clone();
                astray = 0;
            } else {
                astray += 1;
            }
            // A real orbit comes closer with every step, or never arrives; a
            // complex one may turn away first.
            let patience = if on_axis { 0 } else { PATIENCE };
            if !closer.is_finite() || astray > patience {
                return Err(format!(
                    "pentation: no height found: the backward orbit of the value under the \
                     super-logarithm does not come to the fixed point {:.12} of b^^x (it stays at \
                     {})",
                    DisplayFloat(&self.fixed),
                    shown(&y)
                ));
            }
            y = next;
            off = closer;
            steps += 1;
        }
        let t = self.invert(&y)?;
        if cnum::is_zero(&t) {
            return Err(format!(
                "pentation: the value is the fixed point {:.12} of b^^x, which b^^^h approaches as \
                 the height falls and never takes",
                DisplayFloat(&self.fixed)
            ));
        }
        let scale = cnum::abs(&y, prec).max(&Float::with_val_64(prec, 1));
        let loss = (scale / cnum::abs(&t, prec)).ln().max(&Float::new_64(prec));
        Ok((t, steps, loss))
    }

    /// `c` from the backward orbit of `-1`, two steps below 1; the height
    /// `-2` must then give `-1` back through the evaluation of the values.
    fn normalize(&mut self) -> Result<(), String> {
        let prec = self.prec;
        let minus_one = Complex::with_val_64(prec, (-1, 0));
        let (t, steps, loss) = self.coordinate(&minus_one)?;
        let steps = steps + 2u32;
        let power = Float::with_val_64(prec, &self.rate * &steps).exp();
        self.unit = Float::with_val_64(prec, t.real() * power);
        self.unit_loss = loss;
        if !(self.unit.is_finite() && self.unit > 0) {
            return Err("pentation: the normalization is not a positive number".into());
        }
        let (value, log_amplification) = self.value(&Complex::with_val_64(prec, (-2, 0)))?;
        let defect = distance(&value, &minus_one, prec);
        let allowed = self.tolerance(3) * log_amplification.exp();
        report(|| {
            format!(
                "c = {:.20}; the height -2 gives -1 within {:.3e} (allowed {:.3e})",
                DisplayFloat(&self.unit),
                DisplayFloat(&defect),
                DisplayFloat(&allowed)
            )
        });
        if !defect.is_finite() || defect > allowed {
            return Err(format!(
                "pentation: the normalization fails: the height -2 gives -1 only within {:.3e} \
                 (allowed {:.3e})",
                DisplayFloat(&defect),
                DisplayFloat(&allowed)
            ));
        }
        Ok(())
    }

    /// `b^^^h`, and the logarithm of the factor by which the relative errors
    /// of the height, of the tetration and of the constants grow in it.
    fn value(&self, h: &Complex) -> Result<(Complex, Float), String> {
        let prec = self.prec;
        let zero = Float::new_64(prec);
        // |c lambda^h| against the disk: the tetrations left after the series.
        let reach = Float::with_val_64(prec, &self.rate * h.real()) + self.unit.clone().ln()
            - self.disk.clone().ln();
        let steps = if reach > 0 {
            (reach / &self.rate)
                .ceil()
                .to_integer()
                .ok_or("pentation: the height is not finite")?
        } else {
            Integer::new()
        };
        let exact = prec.max(h.real().prec_64()).max(h.imag().prec_64());
        let lowered = Complex::with_val_64(
            exact,
            (Float::with_val_64(exact, h.real() - &steps), h.imag()),
        );
        let exponent = Complex::with_val_64(prec, &lowered * &self.rate);
        // Below the range of the numbers the series is its first term.
        let w = match cnum::exp_or_vanishing(&exponent, prec)? {
            Some(power) => Complex::with_val_64(prec, power * &self.unit),
            None => Complex::new_64(prec),
        };
        let real_height = h.imag().is_zero();
        let (start, slope) = self.poincare(&w);
        let start = if real_height {
            real(start.real(), prec)
        } else {
            start
        };
        // A relative error of w in the relative error of P(w), and that of w:
        // the height times ln lambda, and the error of c.
        let turn = cnum::abs(&Complex::with_val_64(prec, &lowered * &self.rate), prec) + 1u32;
        let lever = cnum::abs(&Complex::with_val_64(prec, &w * slope), prec)
            / cnum::abs(&start, prec).max(&Float::with_val_64(prec, 1));
        let entry = if lever.is_zero() {
            Float::with_val_64(prec, Special::NegInfinity)
        } else {
            lever.ln() + (turn + self.unit_loss.clone().exp()).ln()
        };
        let tetrate = |z: &Complex, last: bool| -> Result<Complex, String> {
            let value = self.tower.value(z, last)?;
            Ok(if real_height {
                real(value.real(), prec)
            } else {
                value
            })
        };
        let climbed = climb(&tetrate, &start, &steps, false, prec)?;
        let through = Float::with_val_64(prec, &entry + &climbed.from_start);
        let log_amplification =
            climbed.worst.max(&through).max(&zero) + Float::with_val_64(prec, 2).ln();
        Ok((climbed.value, log_amplification))
    }

    /// The height of `z`, and the logarithm of the factor by which relative
    /// errors of `z` and of the arithmetic grow in its relative error.
    fn height(&self, z: &Complex) -> Result<(Complex, Float), String> {
        let prec = self.prec;
        let (t, steps, loss) = self.coordinate(z)?;
        // t lambda^steps = c lambda^h.
        let ratio = Complex::with_val_64(prec, &t / &self.unit);
        let mut height = cnum::ln_complex(&ratio, prec) / &self.rate;
        *height.mut_real() += &steps;
        let size = cnum::abs(&height, prec);
        if size.is_zero() {
            return Ok((height, Float::new_64(prec)));
        }
        let errors = loss.exp() + self.unit_loss.clone().exp();
        let log_loss = (errors / (size * &self.rate))
            .ln()
            .max(&Float::new_64(prec));
        Ok((height, log_loss))
    }

    /// The pentation at `x` must give `target` back, within what a few
    /// units of the last requested digit of `x` change.
    fn verify(&self, x: &Complex, target: &Complex, digits: u64, name: &str) -> Result<(), String> {
        let prec = self.prec;
        let (image, log_amplification) = self.value(x)?;
        let error = distance(&image, target, prec);
        let last = cnum::epsilon(digits, prec);
        let moved = Complex::with_val_64(prec, x * (last.clone() + 1u32));
        let response = match self.value(&moved) {
            Ok((other, _)) => distance(&other, &image, prec),
            Err(_) => Float::new_64(prec),
        };
        let scale = cnum::abs(target, prec).max(&cnum::abs(&image, prec));
        let allowed = response * 16u32 + scale * self.tolerance(3) * log_amplification.exp();
        if !error.is_finite() || error > allowed {
            return Err(format!(
                "{name}: verification failed: the pentation of the result differs from the value \
                 by {:.3e} (allowed {:.3e})",
                DisplayFloat(&error),
                DisplayFloat(&allowed)
            ));
        }
        Ok(())
    }
}

/// The digits that the place of the fixed point costs, as `reserve` counts
/// them for a real base: by the size of a complex base and of its logarithm.
fn reserve_wide(base: &Complex, prec: u64) -> Result<u64, String> {
    let size = cnum::abs(base, prec);
    let rate = cnum::abs(&cnum::ln_complex(base, prec), prec);
    if size.is_zero() || rate.is_zero() {
        return Err(format!("pentation: {TOWER_ONLY}"));
    }
    let decade = Float::with_val_64(prec, 10).ln();
    let far = size.ln() * 2u32 / &decade;
    let near = -rate.ln() / decade;
    far.max(&near)
        .max(&Float::new_64(prec))
        .ceil()
        .to_integer()
        .and_then(|digits| digits.to_u64())
        .ok_or_else(|| "pentation: the base is too large or too close to 1".into())
}

/// The largest size among the numbers.
fn largest(numbers: &[Complex], prec: u64) -> Float {
    numbers.iter().fold(Float::new_64(prec), |most, number| {
        most.max(&cnum::abs(number, prec))
    })
}

/// The tetration `z -> b^^z` of a base that is not a real number above 1,
/// with `Im b >= 0`, to `digits` digits: the function of the dispatcher,
/// and its super-logarithm. A base whose two primary fixed points repel
/// costs the dispatcher a solve of the two-sided theta mapping with every
/// value; `adopt` makes that solve once and keeps it.
struct Wide {
    base: Complex,
    prec: u64,
    digits: u64,
    solved: RefCell<Option<kneser_complex::ComplexKneserState>>,
}

impl Wide {
    fn new(base: &Complex, prec: u64, digits: u64) -> Result<Wide, String> {
        cnum::require_precision(prec, digits)?;
        Ok(Wide {
            base: Complex::with_val_64(prec, base),
            prec,
            digits,
            solved: RefCell::new(None),
        })
    }

    /// Solves the two-sided theta mapping of the base and keeps it for the
    /// values, if it is the function of the dispatcher: the dispatcher
    /// answers some bases outside the Shell-Thron region by regular
    /// iteration at one fixed point, which is another function. The orbit
    /// tells: each of its points is the super-logarithm of the one before,
    /// so the tetration of the dispatcher takes it back there, and the
    /// solve must do the same, to half of the digits (the two functions
    /// differ in their first ones).
    fn adopt(&self, orbit: &[Complex]) {
        if cnum::cauchy_only() {
            return;
        }
        let state = match kneser_complex::setup_complex_kneser(&self.base, self.prec, self.digits) {
            Ok(state) => state,
            Err(error) => {
                report(|| format!("no theta mapping is kept ({error}): every value is dispatched"));
                return;
            }
        };
        self.solved.replace(Some(state));
        let allowed = cnum::epsilon((self.digits / 2).max(1), self.prec);
        let same = orbit.windows(2).take(2).all(|pair| {
            let scale = cnum::abs(&pair[0], self.prec).max(&Float::with_val_64(self.prec, 1));
            match self.value(&pair[1], true) {
                Ok(value) => distance(&value, &pair[0], self.prec) <= scale * &allowed,
                Err(_) => false,
            }
        });
        if !same {
            report(|| {
                "the two-sided theta mapping is not the tetration that the dispatcher computes \
                 for this base: every value is dispatched"
                    .into()
            });
            self.solved.replace(None);
        }
    }

    /// `b^^z`; without `relative` as `Tower::value`.
    fn value(&self, z: &Complex, relative: bool) -> Result<Complex, String> {
        if whole(z) || self.solved.borrow().is_none() {
            let value = quietly(|| dispatch::tetrate(&self.base, z, self.prec, self.digits))?;
            return Ok(Complex::with_val_64(self.prec, value));
        }
        loop {
            let (value, lost, held) = {
                let solved = self.solved.borrow();
                let Some(state) = solved.as_ref() else {
                    return Err("pentation: the theta mapping of the base is gone".into());
                };
                let (value, _, mut log_amplification) = state.evaluate(z)?;
                let size = cnum::abs(&value, self.prec);
                if !relative && size < 1 && log_amplification.is_finite() {
                    log_amplification =
                        (log_amplification + size.ln()).max(&Float::new_64(self.prec));
                }
                (value, digits_of(&log_amplification)?, state.digits)
            };
            let needed = self
                .digits
                .checked_add(lost)
                .and_then(|sum| sum.checked_add(3))
                .ok_or("pentation: the conditioning exceeds the supported precision count")?;
            if needed <= held {
                return Ok(Complex::with_val_64(self.prec, value));
            }
            report(|| format!("tetration refined to {} internal digits", needed + 3));
            let refined = match self.solved.borrow().as_ref() {
                Some(state) => state.refine(needed + 3)?,
                None => return Err("pentation: the theta mapping of the base is gone".into()),
            };
            self.solved.replace(Some(refined));
        }
    }

    /// `b^^z` at each of the points, none of them a whole number. Where the
    /// dispatcher computes them, each is a computation of its own: they run
    /// side by side in the multithreaded mode, to the same digits.
    fn values(&self, points: &[Complex]) -> Result<Vec<Complex>, String> {
        if self.solved.borrow().is_some() {
            return points.iter().map(|point| self.value(point, true)).collect();
        }
        let (base, prec, digits) = (&self.base, self.prec, self.digits);
        quietly(|| {
            kneser::map_points(points, |point| {
                dispatch::tetrate(base, point, prec, digits)
                    .map(|value| Complex::with_val_64(prec, value))
            })
        })
    }

    /// The super-logarithm of `z`: a height at which `b^^z` is `z`.
    fn height(&self, z: &Complex) -> Result<Complex, String> {
        let height = quietly(|| inverse::slog(&self.base, z, self.prec, self.digits))?;
        Ok(Complex::with_val_64(self.prec, height))
    }
}

/// The steps that the backward orbit of -1 may take without making a
/// smaller one than it has made.
const STALL: usize = 32;

/// The backward orbit `-1, slog(-1), slog(slog(-1)), ...` of the tower, up
/// to where it is the geometric approach to a fixed point of `b^^z`: three
/// steps in a row that shrink by one factor, the last of them `2^-12` of
/// its place.
fn descent(wide: &Wide) -> Result<Vec<Complex>, String> {
    let prec = wide.prec;
    let astray = |at: &Complex, why: &str| {
        format!(
            "pentation: the backward orbit of -1 under the super-logarithm reaches no fixed \
             point of b^^z (at {}: {why}): this base has the tower of the whole heights only",
            shown(at)
        )
    };
    let mut points = vec![Complex::with_val_64(prec, (-1, 0))];
    let mut steps: Vec<Float> = Vec::new();
    let mut least: Option<(Float, usize)> = None;
    loop {
        let last = &points[points.len() - 1];
        let next = wide.height(last).map_err(|error| astray(last, &error))?;
        let step = distance(&next, last, prec);
        if !step.is_finite() {
            return Err(astray(last, "the step is not finite"));
        }
        if points.contains(&next) {
            return Err(astray(&next, "it repeats"));
        }
        let place = cnum::abs(&next, prec).max(&Float::with_val_64(prec, 1));
        let count = steps.len();
        match &least {
            Some((smallest, _)) if step >= *smallest => {
                if least.as_ref().is_some_and(|(_, at)| count - at >= STALL) {
                    return Err(astray(&next, "its steps do not shrink"));
                }
            }
            _ => least = Some((step.clone(), count)),
        }
        points.push(next);
        steps.push(step);
        if let [.., a, b, c] = &steps[..] {
            // c/b and b/a are below 1 and an eighth of themselves apart at most.
            let square = Float::with_val_64(prec, b.square_ref());
            let apart = Float::with_val_64(prec, c * a - &square).abs();
            let steady = c < b && b < a && apart * 8u32 <= square;
            if steady && *c <= place >> 12u32 {
                return Ok(points);
            }
        }
    }
}

/// The fixed point that the orbit approaches, and the factor by which its
/// steps shrink. The geometric series of the last steps gives its place to
/// a few digits; secant steps on `b^^z - z` give the others. They begin
/// with the last point of the orbit, whose tetration is the point before
/// it, and may not leave the place that the series gave: where the
/// tetration is another function than the one that the super-logarithm
/// inverted, they would.
fn landing(wide: &Wide, orbit: &[Complex]) -> Result<(Complex, Complex), String> {
    let prec = wide.prec;
    let [.., z0, z1, z2] = orbit else {
        return Err("pentation: the backward orbit of -1 is too short".into());
    };
    let before = Complex::with_val_64(prec, z1 - z0);
    let last = Complex::with_val_64(prec, z2 - z1);
    let ratio = Complex::with_val_64(prec, &last / &before);
    let one = cnum::one(prec);
    let rest = Complex::with_val_64(prec, &one - &ratio);
    if !cnum::is_finite(&ratio) || cnum::is_zero(&ratio) || cnum::is_zero(&rest) {
        return Err("pentation: the backward orbit of -1 has no rate of approach".into());
    }
    // z2 + last (r + r^2 + ...).
    let tail = Complex::with_val_64(prec, &last * &ratio) / &rest;
    let guess = Complex::with_val_64(prec, z2 + &tail);
    let reach = cnum::abs(&tail, prec) * 4u32;
    // b^^z - z has the slope 1/r - 1 at the fixed point.
    let slope = Complex::with_val_64(prec, ratio.recip_ref()) - &one;
    let lost = |why: String| {
        format!(
            "pentation: the backward orbit of -1 under the super-logarithm settles at {}, where \
             b^^z has no fixed point ({why}): the tetration of this base is not the inverse of \
             its super-logarithm there, and the base has the tower of the whole heights only",
            shown(&guess)
        )
    };
    let defect = |x: &Complex| -> Result<Complex, String> { Ok(wide.value(x, true)? - x) };
    let floor = cnum::epsilon(wide.digits + 2, prec);
    let enough = cnum::epsilon(wide.digits.saturating_sub(4).max(1), prec);
    let mut earlier = (z2.clone(), Complex::with_val_64(prec, z1 - z2));
    let mut x = guess.clone();
    let mut g = defect(&x)?;
    loop {
        if cnum::is_zero(&g) {
            return Ok((x, ratio));
        }
        let rise = Complex::with_val_64(prec, &g - &earlier.1);
        let step = if cnum::is_zero(&rise) {
            Complex::with_val_64(prec, &g / &slope)
        } else {
            Complex::with_val_64(prec, &x - &earlier.0) * &g / rise
        };
        let next = Complex::with_val_64(prec, &x - &step);
        let size = cnum::abs(&step, prec);
        if !size.is_finite() || distance(&next, &guess, prec) > reach {
            return Err(lost(format!(
                "b^^z - z is {:.3e} there",
                DisplayFloat(&cnum::abs(&g, prec))
            )));
        }
        let place = cnum::abs(&next, prec).max(&Float::with_val_64(prec, 1));
        if size <= Float::with_val_64(prec, &place * &floor) {
            return Ok((next, ratio));
        }
        let image = defect(&next)?;
        if cnum::abs(&image, prec) >= cnum::abs(&g, prec) {
            // The steps have come to the accuracy of the tetration, or to nothing.
            if cnum::abs(&g, prec) <= place * enough {
                return Ok((x, ratio));
            }
            return Err(lost(format!(
                "b^^z - z stays at {:.3e}",
                DisplayFloat(&cnum::abs(&g, prec))
            )));
        }
        earlier = (
            std::mem::replace(&mut x, next),
            std::mem::replace(&mut g, image),
        );
    }
}

/// The terms of the Taylor series of `b^^z` at `centre` on the circle of
/// the radius `radius`, from `count` values there: the entry `k` is the
/// coefficient of the order `k` times `radius^k`, where the function is
/// analytic within the circle and the terms from the order `count` on are
/// nothing.
fn terms(
    wide: &Wide,
    centre: &Complex,
    radius: &Float,
    count: usize,
) -> Result<Vec<Complex>, String> {
    let prec = wide.prec;
    cnum::check_complex_storage(count as u128, prec)?;
    let pi = Float::with_val_64(prec, Constant::Pi);
    let points: Vec<Complex> = (0..count)
        .map(|j| {
            let angle =
                Float::with_val_64(prec, &pi * 2u32) * Integer::from(j) / Integer::from(count);
            let (sin, cos) = angle.sin_cos(Float::new_64(prec));
            let offset = Complex::with_val_64(prec, (cos * radius, sin * radius));
            Complex::with_val_64(prec, centre + &offset)
        })
        .collect();
    let mut samples = wide.values(&points)?;
    fft::fft(&mut samples, prec, false);
    let scale = Float::with_val_64(prec, 1) / Integer::from(count);
    for sample in &mut samples {
        *sample *= &scale;
    }
    Ok(samples)
}

/// The circles that are tried around the fixed point of a base: each half
/// of the one before.
const CIRCLES: u32 = 24;

/// The Taylor coefficients of `b^^z` at its fixed point `centre`, and the
/// radius of the circle whose values gave them. Where the singular points
/// and the cuts of the tetration of a complex base lie is not known
/// beforehand; 16 values on a circle show them. Where the function is
/// analytic far beyond the circle its terms fall fast, and the upper half
/// of the 16 is below `3^-5` of the first ones: that takes a factor of
/// 0.46 an order or less. With a singular point closer, or a cut through
/// the circle, it is not, and the circle is halved. On half of a circle
/// that passed, the terms fall by 0.23 an order or faster, more than two
/// bits: `prec/2 + 16` points leave what they fold onto the lower orders
/// below the precision, and the last eighth of the terms has to be down
/// at the accuracy of the values.
fn taylor_wide(wide: &Wide, centre: &Complex) -> Result<(Vec<Complex>, Float), String> {
    let prec = wide.prec;
    let unfit = |why: &str| {
        format!(
            "pentation: b^^z is not analytic around its fixed point {} ({why}): this base has \
             no regular iteration there, only the tower of the whole heights",
            shown(centre)
        )
    };
    // The logarithmic singular point of a tetration at the height -2.
    let mut radius = distance(centre, &Complex::with_val_64(prec, (-2, 0)), prec) / 4u32;
    let mut tried = 0u32;
    loop {
        if radius.is_zero() || !radius.is_finite() {
            return Err(unfit("it is the singular height -2"));
        }
        let probe = terms(wide, centre, &radius, 16)?;
        let head = largest(&probe[1..4], prec);
        if head.is_zero() {
            return Err(unfit("the tetration is constant there"));
        }
        if largest(&probe[8..], prec) * 243u32 <= head {
            break;
        }
        tried += 1;
        if tried == CIRCLES {
            return Err(unfit(
                "a cut or a singular point of this tetration lies at it",
            ));
        }
        radius /= 2u32;
    }
    radius /= 2u32;
    let count = usize::try_from(prec / 2 + 16)
        .ok()
        .and_then(usize::checked_next_power_of_two)
        .ok_or("pentation: the precision is not addressable")?;
    let found = terms(wide, centre, &radius, count)?;
    let size = largest(&found[..4], prec);
    let end = largest(&found[count - count / 8..], prec);
    if end > size * cnum::epsilon(wide.digits.saturating_sub(3).max(1), prec) {
        return Err(unfit(
            "its Taylor series does not converge as 16 values promised",
        ));
    }
    report(|| {
        format!(
            "Taylor series at the fixed point from {count} values on the circle of the radius \
             {:.6e} ({tried} circles halved)",
            DisplayFloat(&radius)
        )
    });
    let mut scale = Float::with_val_64(prec, 1);
    let mut coefficients = Vec::with_capacity(count);
    for term in &found {
        coefficients.push(Complex::with_val_64(prec, term * &scale));
        scale /= &radius;
    }
    Ok((coefficients, radius))
}

/// `poincare` with complex coefficients.
fn poincare_wide(taylor: &[Complex], disk: &Float, prec: u64) -> Result<Vec<Complex>, String> {
    let lambda = &taylor[1];
    let bits = usize::try_from(prec).map_err(|_| "pentation: the precision is not addressable")?;
    let small = Float::with_val_64(prec, disk) >> (bits + 16);
    let mut series = vec![Complex::new_64(prec), cnum::one(prec)];
    // powers[k - 2][n - k] is the coefficient of w^n in (P - L)^k.
    let mut powers: Vec<Vec<Complex>> = Vec::new();
    let mut scale = Float::with_val_64(prec, disk);
    let mut multiplier = lambda.clone();
    let mut below = 0u32;
    for n in 2..taylor.len() {
        powers.push(Vec::new());
        let mut sum = Complex::new_64(prec);
        for k in 2..=n {
            let mut entry = Complex::new_64(prec);
            for i in k - 1..n {
                let lower = if k == 2 {
                    &series[i]
                } else {
                    &powers[k - 3][i + 1 - k]
                };
                entry += Complex::with_val_64(prec, lower * &series[n - i]);
            }
            sum += Complex::with_val_64(prec, &taylor[k] * &entry);
            powers[k - 2].push(entry);
        }
        multiplier *= lambda;
        scale *= disk;
        let coefficient = sum / Complex::with_val_64(prec, &multiplier - lambda);
        if !cnum::is_finite(&coefficient) {
            return Err("pentation: the series at the fixed point is not finite".into());
        }
        let term = cnum::abs(&coefficient, prec) * &scale;
        series.push(coefficient);
        below = if term <= small { below + 1 } else { 0 };
        if below == 2 {
            break;
        }
    }
    Ok(series)
}

/// The regular iteration of `z -> b^^z` for a base that is not a real
/// number above 1: `Regular` with complex numbers, at the fixed point that
/// the tower itself leads to. The backward orbit `1, 0, -1, slog(-1), ...`
/// of the whole heights falls into a fixed point `L` of `b^^z` that repels
/// (for a real base above 1 it is the real one between -2 and -1), and the
/// pentation is `P(c lambda^h)` again: `P` the Poincare function of `L`,
/// `lambda = (d/dz) b^^z` there, `lambda^h` by the principal logarithm of
/// `lambda`, and `c` with `P(c) = 1` on that orbit. The tetration and its
/// super-logarithm are those of this crate, with their branches.
struct Orbital {
    wide: Wide,
    prec: u64,
    digits: u64,
    /// The fixed point `L`.
    fixed: Complex,
    lambda: Complex,
    /// The principal `Log lambda`.
    rate: Complex,
    /// `p_1 = 1, p_2, ...`; the entry 0 is not used.
    series: Vec<Complex>,
    /// The radius up to which the series is used.
    disk: Float,
    /// `c`: `P(c) = 1`.
    unit: Complex,
    /// As `Regular::unit_loss`.
    unit_loss: Float,
}

impl Orbital {
    fn new(base: &Complex, prec: u64, digits: u64) -> Result<Orbital, String> {
        let spare = reserve_wide(base, prec)?;
        let placed = digits
            .checked_add(spare)
            .ok_or("pentation: precision count overflow")?;
        let prec = prec.max(cnum::checked_digits_to_bits(placed)?);
        let wide = Wide::new(base, prec, digits)?;
        let orbit = descent(&wide)?;
        wide.adopt(&orbit);
        let (fixed, ratio) = landing(&wide, &orbit)?;
        let (taylor, radius) = taylor_wide(&wide, &fixed)?;
        let lambda = taylor[1].clone();
        let size = cnum::abs(&lambda, prec);
        if !(size.is_finite() && size > 1) {
            return Err(format!(
                "pentation: the fixed point {} of b^^z does not repel (the slope there has the \
                 size {:.6})",
                shown(&fixed),
                DisplayFloat(&size)
            ));
        }
        // The orbit came in by the factor 1/lambda.
        let turned = Complex::with_val_64(prec, &lambda * &ratio) - 1u32;
        if cnum::abs(&turned, prec) * 2u32 > 1 {
            return Err(format!(
                "pentation: the backward orbit of -1 does not come to the fixed point {} of b^^z \
                 at the rate of its slope",
                shown(&fixed)
            ));
        }
        // The series of P reaches lambda times as far, or nearly.
        let disk = Float::with_val_64(prec, &size * &radius) / 2u32;
        let series = poincare_wide(&taylor, &disk, prec)?;
        report(|| {
            format!(
                "base {}: fixed point {}, multiplier {}, {} Taylor coefficients, {} terms of the \
                 Poincare series",
                shown(base),
                shown(&fixed),
                shown(&lambda),
                taylor.len(),
                series.len() - 1
            )
        });
        let mut state = Orbital {
            wide,
            prec,
            digits,
            fixed,
            rate: cnum::ln_complex(&lambda, prec),
            lambda,
            series,
            disk,
            unit: cnum::one(prec),
            unit_loss: Float::new_64(prec),
        };
        state.settle()?;
        state.normalize()?;
        Ok(state)
    }

    fn tolerance(&self, margin: u64) -> Float {
        cnum::epsilon(self.digits.saturating_sub(margin).max(1), self.prec)
    }

    /// `P(w)` and `P'(w)`.
    fn poincare(&self, w: &Complex) -> (Complex, Complex) {
        let prec = self.prec;
        let mut value = Complex::new_64(prec);
        let mut slope = Complex::new_64(prec);
        for coefficient in self.series[1..].iter().rev() {
            slope = Complex::with_val_64(prec, &slope * w) + &value;
            value = Complex::with_val_64(prec, &value * w) + coefficient;
        }
        let slope = Complex::with_val_64(prec, &slope * w) + &value;
        let value = Complex::with_val_64(prec, &value * w) + &self.fixed;
        (value, slope)
    }

    /// The largest defect of `P(lambda w) = b^^P(w)` at eight points of the
    /// circle that `lambda` takes onto the rim of the disk.
    fn defect(&self) -> Result<Float, String> {
        let prec = self.prec;
        let pi = Float::with_val_64(prec, Constant::Pi);
        let inner = Float::with_val_64(prec, &self.disk / cnum::abs(&self.lambda, prec));
        let mut worst = Float::new_64(prec);
        for j in 0..8u32 {
            let angle = Float::with_val_64(prec, &pi * (2 * j + 1)) / 16u32;
            let (sin, cos) = angle.sin_cos(Float::new_64(prec));
            let w = Complex::with_val_64(prec, (cos * &inner, sin * &inner));
            let (below, _) = self.poincare(&w);
            let (above, _) = self.poincare(&Complex::with_val_64(prec, &w * &self.lambda));
            let image = self.wide.value(&below, true)?;
            worst = worst.max(&distance(&above, &image, prec));
        }
        Ok(worst)
    }

    /// Accepts the series by its defect, on a smaller disk where the first
    /// one leaves too much.
    fn settle(&mut self) -> Result<(), String> {
        let allowed = self.tolerance(2) * 2u32;
        let mut last: Option<Float> = None;
        loop {
            let defect = self.defect()?;
            report(|| {
                format!(
                    "series defect {:.3e} on the disk {:.6e} (allowed {:.3e})",
                    DisplayFloat(&defect),
                    DisplayFloat(&self.disk),
                    DisplayFloat(&allowed)
                )
            });
            if defect <= allowed {
                return Ok(());
            }
            // A defect that half the radius does not halve is not one of the series.
            if !defect.is_finite()
                || last
                    .as_ref()
                    .is_some_and(|last| defect.clone() * 2u32 > *last)
            {
                return Err(format!(
                    "pentation: the series at the fixed point {} of b^^z keeps the defect {:.3e} \
                     (allowed {:.3e})",
                    shown(&self.fixed),
                    DisplayFloat(&defect),
                    DisplayFloat(&allowed)
                ));
            }
            last = Some(defect);
            self.disk /= 2u32;
        }
    }

    /// The `w` in the disk with `P(w) = y`, for a `y` half a disk from `L`.
    fn invert(&self, y: &Complex) -> Result<Complex, String> {
        let prec = self.prec;
        let mut w = Complex::with_val_64(prec, y - &self.fixed);
        let mut last: Option<Float> = None;
        loop {
            let (value, slope) = self.poincare(&w);
            if cnum::is_zero(&slope) {
                return Err("pentation: the series at the fixed point is not one-to-one".into());
            }
            let step = Complex::with_val_64(prec, &value - y) / slope;
            let size = cnum::abs(&step, prec);
            if size.is_zero() || last.as_ref().is_some_and(|last| size >= *last) {
                return Ok(w);
            }
            w -= step;
            if cnum::abs(&w, prec) > self.disk {
                return Err("pentation: the series at the fixed point is not one-to-one".into());
            }
            last = Some(size);
        }
    }

    /// As `Regular::coordinate`: the backward orbit of `z` under the
    /// super-logarithm into the disk. The series takes a value at more
    /// than one point of its disk, and each of them would be a coordinate:
    /// the one of the orbit is where the next step of the orbit is the
    /// step of the series, `slog(P(t)) = P(t / lambda)`. Near the fixed
    /// point that holds, the super-logarithm being the inverse of `b^^z`
    /// that fixes it; the orbit is followed until it does.
    fn coordinate(&self, z: &Complex) -> Result<(Complex, Integer, Float), String> {
        let prec = self.prec;
        let near = Float::with_val_64(prec, &self.disk / 2u32);
        let same = cnum::epsilon((self.digits / 2).max(1), prec);
        let one = Float::with_val_64(prec, 1);
        let mut y = Complex::with_val_64(prec, z);
        let mut steps = Integer::new();
        let mut off = distance(&y, &self.fixed, prec);
        let mut least = off.clone();
        let mut astray = 0u32;
        loop {
            if off.is_zero() {
                return Err(format!(
                    "pentation: the value is the fixed point {} of b^^z, which b^^^h approaches \
                     as the height falls and never takes",
                    shown(&self.fixed)
                ));
            }
            let next = self
                .wide
                .height(&y)
                .map_err(|error| format!("pentation: backward orbit: {error}"))?;
            if off <= near {
                if let Ok(t) = self.invert(&y) {
                    let lower = Complex::with_val_64(prec, &t / &self.lambda);
                    let (expected, _) = self.poincare(&lower);
                    let scale = cnum::abs(&next, prec).max(&one);
                    if !cnum::is_zero(&t) && distance(&next, &expected, prec) <= scale * &same {
                        let scale = cnum::abs(&y, prec).max(&one);
                        let loss = (scale / cnum::abs(&t, prec)).ln().max(&Float::new_64(prec));
                        return Ok((t, steps, loss));
                    }
                }
            }
            let closer = distance(&next, &self.fixed, prec);
            if closer < least {
                least = closer.clone();
                astray = 0;
            } else {
                astray += 1;
            }
            if !closer.is_finite() || astray > PATIENCE {
                return Err(format!(
                    "pentation: no height found: the backward orbit of the value under the \
                     super-logarithm does not come to the fixed point {} of b^^z (it stays at {})",
                    shown(&self.fixed),
                    shown(&y)
                ));
            }
            y = next;
            off = closer;
            steps += 1;
        }
    }

    /// `c` from the backward orbit of `-1`, two steps below 1; the height
    /// `-2` must then give `-1` back through the evaluation of the values.
    fn normalize(&mut self) -> Result<(), String> {
        let prec = self.prec;
        let minus_one = Complex::with_val_64(prec, (-1, 0));
        let (t, steps, loss) = self.coordinate(&minus_one)?;
        let count = Float::with_val_64(prec, steps + 2u32);
        let power = cnum::checked_exp(&Complex::with_val_64(prec, &self.rate * &count), prec)?;
        self.unit = t * power;
        self.unit_loss = loss;
        if !cnum::is_finite(&self.unit) || cnum::is_zero(&self.unit) {
            return Err("pentation: the normalization is not a number".into());
        }
        let (value, log_amplification) = self.value(&Complex::with_val_64(prec, (-2, 0)))?;
        let defect = distance(&value, &minus_one, prec);
        let allowed = self.tolerance(3) * log_amplification.exp();
        report(|| {
            format!(
                "c = {}; the height -2 gives -1 within {:.3e} (allowed {:.3e})",
                shown(&self.unit),
                DisplayFloat(&defect),
                DisplayFloat(&allowed)
            )
        });
        if !defect.is_finite() || defect > allowed {
            return Err(format!(
                "pentation: the normalization fails: the height -2 gives -1 only within {:.3e} \
                 (allowed {:.3e})",
                DisplayFloat(&defect),
                DisplayFloat(&allowed)
            ));
        }
        Ok(())
    }

    /// As `Regular::value`.
    fn value(&self, h: &Complex) -> Result<(Complex, Float), String> {
        let prec = self.prec;
        let zero = Float::new_64(prec);
        // |c lambda^h| against the disk: the tetrations left after the series.
        let turned = Complex::with_val_64(prec, &self.rate * h);
        let reach = Float::with_val_64(prec, turned.real()) + cnum::abs(&self.unit, prec).ln()
            - self.disk.clone().ln();
        let steps = if reach > 0 {
            (reach / self.rate.real())
                .ceil()
                .to_integer()
                .ok_or("pentation: the height is not finite")?
        } else {
            Integer::new()
        };
        let exact = prec.max(h.real().prec_64()).max(h.imag().prec_64());
        let lowered = Complex::with_val_64(
            exact,
            (Float::with_val_64(exact, h.real() - &steps), h.imag()),
        );
        let exponent = Complex::with_val_64(prec, &lowered * &self.rate);
        // Below the range of the numbers the series is its first term.
        let w = match cnum::exp_or_vanishing(&exponent, prec)? {
            Some(power) => power * &self.unit,
            None => Complex::new_64(prec),
        };
        let (start, slope) = self.poincare(&w);
        // A relative error of w in the relative error of P(w), and that of w:
        // the height times ln lambda, and the error of c.
        let turn = cnum::abs(&exponent, prec) + 1u32;
        let lever = cnum::abs(&Complex::with_val_64(prec, &w * slope), prec)
            / cnum::abs(&start, prec).max(&Float::with_val_64(prec, 1));
        let entry = if lever.is_zero() {
            Float::with_val_64(prec, Special::NegInfinity)
        } else {
            lever.ln() + (turn + self.unit_loss.clone().exp()).ln()
        };
        let tetrate =
            |z: &Complex, last: bool| -> Result<Complex, String> { self.wide.value(z, last) };
        let climbed = climb(&tetrate, &start, &steps, false, prec)?;
        let through = Float::with_val_64(prec, &entry + &climbed.from_start);
        let log_amplification =
            climbed.worst.max(&through).max(&zero) + Float::with_val_64(prec, 2).ln();
        Ok((climbed.value, log_amplification))
    }

    /// As `Regular::height`: one of the heights of `z`, the one that the
    /// backward orbit gives. `lambda^h` has the period `2 pi i / Log lambda`
    /// in `h`, which is not on the imaginary axis as it is for a real base
    /// above 1: of the heights that differ by whole periods, the answer is
    /// the one beside the real axis. With `xi = h Log lambda` and `n` the
    /// whole number nearest to `Re xi / Re Log lambda`, that is the one
    /// whose `Im xi - n Im Log lambda` lies in `(-pi, pi]`: every real
    /// height is such a one, so a real height is found again as itself.
    fn height(&self, z: &Complex) -> Result<(Complex, Float), String> {
        let prec = self.prec;
        let (t, steps, loss) = self.coordinate(z)?;
        // t lambda^steps = c lambda^h.
        let ratio = Complex::with_val_64(prec, &t / &self.unit);
        let mut height = cnum::ln_complex(&ratio, prec) / &self.rate;
        *height.mut_real() += &steps;
        let turned = Complex::with_val_64(prec, &height * &self.rate);
        let whole = Float::with_val_64(prec, turned.real() / self.rate.real()).round();
        let angle = Float::with_val_64(prec, turned.imag() - whole * self.rate.imag());
        let pi = Float::with_val_64(prec, Constant::Pi);
        let circle = Float::with_val_64(prec, &pi * 2u32);
        let turns = ((angle - pi) / &circle).ceil();
        if !turns.is_zero() {
            let period = Complex::with_val_64(prec, (Float::new_64(prec), circle)) / &self.rate;
            height -= period * turns;
        }
        let size = cnum::abs(&height, prec);
        if size.is_zero() {
            return Ok((height, Float::new_64(prec)));
        }
        let errors = loss.exp() + self.unit_loss.clone().exp();
        let log_loss = (errors / (size * cnum::abs(&self.rate, prec)))
            .ln()
            .max(&Float::new_64(prec));
        Ok((height, log_loss))
    }

    /// As `Regular::verify`.
    fn verify(&self, x: &Complex, target: &Complex, digits: u64, name: &str) -> Result<(), String> {
        let prec = self.prec;
        let (image, log_amplification) = self.value(x)?;
        let error = distance(&image, target, prec);
        let last = cnum::epsilon(digits, prec);
        let moved = Complex::with_val_64(prec, x * (last.clone() + 1u32));
        let response = match self.value(&moved) {
            Ok((other, _)) => distance(&other, &image, prec),
            Err(_) => Float::new_64(prec),
        };
        let scale = cnum::abs(target, prec).max(&cnum::abs(&image, prec));
        let allowed = response * 16u32 + scale * self.tolerance(3) * log_amplification.exp();
        if !error.is_finite() || error > allowed {
            return Err(format!(
                "{name}: verification failed: the pentation of the result differs from the value \
                 by {:.3e} (allowed {:.3e})",
                DisplayFloat(&error),
                DisplayFloat(&allowed)
            ));
        }
        Ok(())
    }
}

/// The conjugate of a number, with its precision.
fn mirrored(z: &Complex) -> Complex {
    Complex::with_val_64(z.real().prec_64().max(z.imag().prec_64()), z.conj_ref())
}

/// Whether a base lies below the real axis: its pentation is the mirror
/// image of that of its conjugate, as its tetration is.
fn lower(b: &Complex) -> bool {
    !b.imag().is_zero() && b.imag().is_sign_negative()
}

/// What an error says about a base below the real axis: its numbers are
/// those of the base above.
fn of_the_mirror_image(error: String) -> String {
    format!("{error} (said of the mirror image of the base, above the real axis)")
}

/// Refuses a neutral base, on the edge of the Shell-Thron region, as the
/// dispatcher of the tetration does at a height that is no whole number:
/// such a base has no heights to iterate. It is told here, with the base
/// as the run reads it: read with more digits it would be a base next to
/// that one, whose tetration takes ever longer. Nothing is computed for it
/// but the fixed point of `b^z`.
fn probe(b: &Complex, prec: u64) -> Result<(), String> {
    let region = regions::classify(b, prec)?;
    match dispatch::neutral_base(&region, prec) {
        Some(refusal) => Err(format!(
            "pentation: the tetration of the base {} has no heights but the whole ones \
             ({refusal}): the base has the tower of the whole heights only",
            shown(b)
        )),
        None => Ok(()),
    }
}

/// `b^^^h` for a base that is not a real number above 1, at a height that
/// is not one of the tower.
fn pentate_wide(b: &Complex, h: &Complex, prec: u64, digits: u64) -> Result<Complex, String> {
    if lower(b) {
        return pentate_wide(&mirrored(b), &mirrored(h), prec, digits)
            .map(|value| mirrored(&value))
            .map_err(of_the_mirror_image);
    }
    if cnum::is_zero(b) || cnum::is_one(b) {
        return Err(format!("pentation: {TOWER_ONLY}"));
    }
    probe(b, prec)?;
    let spare = reserve_wide(b, prec)?;
    let mut work = digits
        .checked_add(GUARD_DIGITS)
        .and_then(|sum| sum.checked_add(spare))
        .ok_or("pentation: precision count overflow")?;
    loop {
        let bits = prec.max(cnum::checked_digits_to_bits(work)?);
        let state = Orbital::new(&Complex::with_val_64(bits, b), bits, work)?;
        let (value, log_amplification) = state.value(&Complex::with_val_64(bits, h))?;
        if !cnum::is_finite(&value) {
            return Err("pentation produced a non-finite result".into());
        }
        let lost = digits_of(&log_amplification)?;
        match more_digits(digits, lost, work)? {
            None => {
                return Ok(Complex::with_val_64(
                    output_precision(prec, digits, lost)?,
                    value,
                ))
            }
            Some(next) => {
                report(|| format!("conditioning: {lost} digits; building with {next}"));
                work = next;
            }
        }
    }
}

/// The penta-logarithm for a base that is not a real number above 1.
fn plog_wide(b: &Complex, z: &Complex, prec: u64, digits: u64) -> Result<Complex, String> {
    if lower(b) {
        return plog_wide(&mirrored(b), &mirrored(z), prec, digits)
            .map(|height| mirrored(&height))
            .map_err(of_the_mirror_image);
    }
    probe(b, prec)?;
    let spare = reserve_wide(b, prec)?;
    let mut work = digits
        .checked_add(GUARD_DIGITS)
        .and_then(|sum| sum.checked_add(spare))
        .ok_or("penta-logarithm: precision count overflow")?;
    loop {
        let bits = prec.max(cnum::checked_digits_to_bits(work)?);
        let state = Orbital::new(&Complex::with_val_64(bits, b), bits, work)?;
        let target = Complex::with_val_64(bits, z);
        let (height, log_loss) = state.height(&target)?;
        let lost = digits_of(&log_loss)?;
        match more_digits(digits, lost, work)? {
            None => {
                state.verify(&height, &target, digits, "penta-logarithm")?;
                return Ok(Complex::with_val_64(
                    output_precision(prec, digits, lost)?,
                    height,
                ));
            }
            Some(next) => {
                report(|| format!("plog conditioning: {lost} digits; building with {next}"));
                work = next;
            }
        }
    }
}

/// `b^^^n` for a whole `n >= -2`: `-1`, `0`, `1`, `b`, and then tetrations
/// of the base, each on top of the last.
fn tower(b: &Complex, n: &Integer, prec: u64, digits: u64) -> Result<Complex, String> {
    if *n < 0 && (cnum::is_zero(b) || cnum::is_one(b)) {
        return Err(
            "pentation: the tetrations of the bases 0 and 1 have no heights below 0 to iterate"
                .into(),
        );
    }
    if *n <= 1 {
        return Ok(match n.to_i32() {
            Some(-2) => Complex::with_val_64(prec, (-1, 0)),
            Some(-1) => cnum::zero(prec),
            Some(0) => cnum::one(prec),
            _ => Complex::with_val_64(prec, b),
        });
    }
    let steps = Integer::from(n - 1u32);
    let whole_base = whole(b) && !b.real().is_sign_negative();
    let mut work = digits
        .checked_add(GUARD_DIGITS)
        .ok_or("pentation: precision count overflow")?;
    loop {
        let bits = prec.max(cnum::checked_digits_to_bits(work)?);
        let base = widened(b, bits, digits)?;
        let solved = match real_base(&base) {
            Some(x) if !whole_base => Some(Tower::new(x, bits, work, 0)?),
            _ => None,
        };
        let tetrate = |z: &Complex, last: bool| -> Result<Complex, String> {
            let value = match &solved {
                Some(solved) => solved.value(z, last)?,
                None => dispatch::tetrate(&base, z, bits, work)?,
            };
            Ok(Complex::with_val_64(bits, value))
        };
        let climbed = climb(&tetrate, &base, &steps, whole_base, bits)?;
        let lost = digits_of(&climbed.worst.max(&Float::new_64(bits)))?;
        match more_digits(digits, lost, work)? {
            None => {
                return Ok(Complex::with_val_64(
                    output_precision(prec, digits, lost)?,
                    climbed.value,
                ))
            }
            Some(next) => {
                report(|| format!("tower conditioning: {lost} digits; working with {next}"));
                work = next;
            }
        }
    }
}

fn check(prec: u64, digits: u64, numbers: [&Complex; 2]) -> Result<(), String> {
    crate::mt::init_pool()?;
    cnum::require_precision(prec, digits)?;
    if !numbers.iter().all(|number| cnum::is_finite(number)) {
        return Err("pentation takes finite numbers".into());
    }
    Ok(())
}

const TOWER_ONLY: &str = "the bases 0 and 1 have the tower of the whole heights only: their \
     tetration has no other heights to iterate";

/// `b^^^h` to `digits` digits with inputs of `prec` bits. The value carries
/// more bits where the inputs had to be read with more.
pub fn pentate(b: &Complex, h: &Complex, prec: u64, digits: u64) -> Result<Complex, String> {
    check(prec, digits, [b, h])?;
    if whole(h) && *h.real() >= -2 {
        let n = h
            .real()
            .to_integer()
            .ok_or("pentation: the height is not finite")?;
        return tower(b, &n, prec, digits);
    }
    let Some(base) = real_base(b) else {
        return pentate_wide(b, h, prec, digits);
    };
    let mut work = first_digits(base, digits)?;
    loop {
        let bits = prec.max(cnum::checked_digits_to_bits(work)?);
        let state = Regular::new(widened(b, bits, digits)?.real(), bits, work)?;
        let (value, log_amplification) = state.value(&Complex::with_val_64(bits, h))?;
        if !cnum::is_finite(&value) {
            return Err("pentation produced a non-finite result".into());
        }
        let lost = digits_of(&log_amplification)?;
        match more_digits(digits, lost, work)? {
            None => {
                return Ok(Complex::with_val_64(
                    output_precision(prec, digits, lost)?,
                    value,
                ))
            }
            Some(next) => {
                report(|| format!("conditioning: {lost} digits; building with {next}"));
                work = next;
            }
        }
    }
}

/// The penta-logarithm: a height `h` with `b^^^h = z`.
pub fn plog(b: &Complex, z: &Complex, prec: u64, digits: u64) -> Result<Complex, String> {
    check(prec, digits, [b, z])?;
    if cnum::is_zero(b) || cnum::is_one(b) {
        return Err(format!("penta-logarithm: {TOWER_ONLY}"));
    }
    // The values of the tower.
    let exact = [(1, 0), (0, -1), (-1, -2)]
        .iter()
        .find(|(value, _)| z.imag().is_zero() && *z.real() == *value)
        .map(|(_, height)| *height);
    if let Some(height) = exact.or((z == b).then_some(1)) {
        return Ok(Complex::with_val_64(prec, (height, 0)));
    }
    let Some(base) = real_base(b) else {
        return plog_wide(b, z, prec, digits);
    };
    let mut work = first_digits(base, digits)?;
    loop {
        let bits = prec.max(cnum::checked_digits_to_bits(work)?);
        let state = Regular::new(widened(b, bits, digits)?.real(), bits, work)?;
        let target = Complex::with_val_64(bits, z);
        let (height, log_loss) = state.height(&target)?;
        let lost = digits_of(&log_loss)?;
        match more_digits(digits, lost, work)? {
            None => {
                state.verify(&height, &target, digits, "penta-logarithm")?;
                return Ok(Complex::with_val_64(
                    output_precision(prec, digits, lost)?,
                    height,
                ));
            }
            Some(next) => {
                report(|| format!("plog conditioning: {lost} digits; building with {next}"));
                work = next;
            }
        }
    }
}

/// `ln b = 1/e` of the base `e^(1/e)`: among the rates of a penta-root
/// it stands for that base itself.
fn parabolic_rate(bits: u64) -> Float {
    Float::with_val_64(bits, -1).exp()
}

/// The base `e^rate`; the rate of `e^(1/e)` gives that number, not an
/// exponential that may be rounded to its neighbour.
fn base_of(rate: &Float, bits: u64) -> Result<Float, String> {
    if *rate == parabolic_rate(rate.prec_64()) {
        return parabolic::eta(bits);
    }
    Ok(Float::with_val_64(bits, rate.exp_ref()))
}

/// `ln b^^^h - ln z` for the real base `b = e^rate`: it increases with the
/// base for a height above 0. A pentation beyond the range of the numbers
/// lies above every value.
fn defect_of(rate: &Float, h: &Float, z: &Float, bits: u64, digits: u64) -> Result<Float, String> {
    let base = real(&base_of(rate, bits)?, bits);
    let value = match pentate(&base, &real(h, bits), bits, digits) {
        Ok(value) => value,
        Err(error) if error.contains("overflow") => {
            return Ok(Float::with_val_64(bits, Special::Infinity));
        }
        Err(error) => return Err(error),
    };
    if !value.imag().is_zero() || *value.real() <= 0 {
        return Err("penta-root: the pentation left the positive numbers".into());
    }
    Ok(Float::with_val_64(bits, value.real().ln_ref()) - Float::with_val_64(bits, z.ln_ref()))
}

/// The base `e^(1/e)` when it is the penta-root. A search cannot end there:
/// the tetrations of the bases next to it take ever longer, and those just
/// above it are out of reach. The pentation of that base is compared with
/// the value directly, to within the change that a few units in the last
/// requested digit of the base cause. That change comes from a base
/// `2^-10` of it below, where regular iteration is still quick (the map
/// `b -> b^^^h` is differentiable across `e^(1/e)`), with the digits that it
/// takes to resolve it.
fn proot_parabolic(z: &Float, h: &Float, prec: u64, digits: u64) -> Result<Option<Float>, String> {
    let overflow = "penta-root: precision count overflow";
    let mut extra = 0u64;
    loop {
        let checked = digits
            .checked_add(GUARD_DIGITS)
            .and_then(|sum| sum.checked_add(extra))
            .ok_or(overflow)?;
        let work = prec.max(cnum::checked_digits_to_bits(checked)?);
        let base = parabolic::eta(work)?;
        let target = Float::with_val_64(work, z);
        let height = real(&Float::with_val_64(work, h), work);
        let at = |base: &Float| -> Option<Float> {
            let value = pentate(&real(base, work), &height, work, checked).ok()?;
            value
                .imag()
                .is_zero()
                .then(|| Float::with_val_64(work, value.real()))
        };
        let Some(value) = at(&base) else {
            return Ok(None);
        };
        let gap = Float::with_val_64(work, &value - &target).abs();
        let scale = target.clone().abs().max(&value.clone().abs());
        // Further than a millionth from the value of that base: another base.
        if !gap.is_finite() || scale.is_zero() || gap > Float::with_val_64(work, &scale >> 20u32) {
            return Ok(None);
        }
        let step = Float::with_val_64(work, &base >> 10u32);
        let Some(lower) = at(&Float::with_val_64(work, &base - &step)) else {
            return Ok(None);
        };
        let rise = Float::with_val_64(work, &value - &lower).abs();
        // The digits that the pentations lose before the base shows.
        let lost = if rise.is_zero() {
            checked
        } else {
            digits_of(
                &Float::with_val_64(work, &scale / &rise)
                    .ln()
                    .max(&Float::new_64(work)),
            )?
        };
        if lost > extra {
            // A base cannot be told from its neighbours at this height.
            if lost > digits.saturating_mul(8).saturating_add(256) {
                return Ok(None);
            }
            extra = lost;
            continue;
        }
        // The change of the value for one unit in the last digit of the base.
        let response = rise / step * &base * cnum::epsilon(digits, work);
        let allowed = scale * cnum::epsilon(checked - 2, work) + response * 16u32;
        if gap > allowed {
            return Ok(None);
        }
        report(|| "proot: the value is the pentation of the base e^(1/e)".into());
        return parabolic::eta(prec).map(Some);
    }
}

/// What the penta-root takes.
const ROOT_DOMAIN: &str = "penta-root: takes a real value above 1 and a real height above 0 (the \
     base is searched among the real numbers above 1), or a value of a size above 1 and a \
     height with a real part above 0, one of them not real (the base is searched among the \
     complex numbers, from the real base of that size at that real part); with the height 1 \
     the base is the value itself";

/// The steps of the search for a complex penta-root, and the halvings of
/// a step that brings the pentation no nearer to the value.
const SEARCH: (u32, u32) = (64, 10);

/// The steps in a row that may bring the pentation less than a tenth
/// nearer to the value: a search that only creeps is given up.
const CREEPING: u32 = 3;

/// Digits of the pentations that locate a complex penta-root, before those
/// of the run refine it: the pentation of a complex base is slow, and the
/// first steps need no more.
const COARSE: u64 = 8;

/// The search for a complex penta-root: `ln b`, the pentation there less the
/// value, and what makes the pentations.
struct Search<'a> {
    value: &'a Complex,
    height: &'a Complex,
    bits: u64,
}

impl Search<'_> {
    /// `b^^^h - z` for `b = e^rate`, with pentations of `digits` digits. A
    /// real rate is a real base, whose pentation is the one of the real
    /// bases.
    fn defect(&self, rate: &Complex, digits: u64) -> Result<Complex, String> {
        let bits = self.bits;
        let base = if rate.imag().is_zero() {
            real(&Float::with_val_64(bits, rate.real().exp_ref()), bits)
        } else {
            cnum::checked_exp(rate, bits)?
        };
        let image = pentate(
            &base,
            &Complex::with_val_64(bits, self.height),
            bits,
            digits,
        )?;
        Ok(Complex::with_val_64(bits, &image - self.value))
    }

    /// The step from `rate`, where the defect is `defect`: halved until the
    /// defect at its end is smaller. `Err`: no part of it makes it smaller,
    /// with what the last base without a pentation said, if there was one.
    fn advance(
        &self,
        rate: &Complex,
        defect: &Complex,
        step: &Complex,
        digits: u64,
    ) -> Result<(Complex, Complex), Option<String>> {
        let bits = self.bits;
        let size = cnum::abs(defect, bits);
        let mut step = step.clone();
        let mut failure: Option<String> = None;
        for _ in 0..=SEARCH.1 {
            let next = Complex::with_val_64(bits, rate - &step);
            if next == *rate {
                break;
            }
            match self.defect(&next, digits) {
                Ok(found) if cnum::abs(&found, bits) < size => return Ok((next, found)),
                Ok(_) => {}
                Err(error) => {
                    report(|| format!("proot: no pentation at ln b = {}: {error}", shown(&next)));
                    failure = Some(error);
                }
            }
            step /= 2u32;
        }
        Err(failure)
    }
}

/// The penta-root of a complex value, or at a complex height: a base `b`
/// with `b^^^h = z`, found by secant steps on `ln b`. They begin at the
/// real base whose pentation at the height `Re h` is `|z|`, with the step
/// of Newton that the real bases next to it give: the pentation of the
/// complex bases next to a real one above 1 continues that of the real
/// bases. The equation has more than one solution. The one that the steps
/// arrive at is the answer, once its pentation is the value again; where
/// they arrive at none, that is an error.
fn proot_wide(z: &Complex, h: &Complex, prec: u64, digits: u64) -> Result<Complex, String> {
    let size = cnum::abs(z, prec);
    if !(size > 1 && *h.real() > 0) {
        return Err(ROOT_DOMAIN.into());
    }
    let overflow = "penta-root: precision count overflow";
    let coarse = COARSE.min(digits);
    let seed = proot(&real(&size, prec), &real(h.real(), prec), prec, coarse)?;
    let mut work = digits.checked_add(GUARD_DIGITS).ok_or(overflow)?;
    let mut bits = prec.max(cnum::checked_digits_to_bits(work)?);
    let mut rate = real(&Float::with_val_64(bits, seed.real().ln_ref()), bits);
    report(|| {
        format!(
            "proot: searching from the real base {} of the size {:.6} at the height {:.6}",
            shown(&seed),
            DisplayFloat(&size),
            DisplayFloat(h.real())
        )
    });
    // The slope of the pentation in ln b, from the real bases beside the seed.
    let (mut defect, mut slope) = {
        let search = Search {
            value: z,
            height: h,
            bits,
        };
        let defect = search.defect(&rate, coarse)?;
        let nudge = Float::with_val_64(bits, rate.real() >> 10u32);
        let beside = Complex::with_val_64(bits, &rate + &nudge);
        let other = search.defect(&beside, coarse)?;
        let slope = Complex::with_val_64(bits, &other - &defect) / nudge;
        (defect, slope)
    };
    let lost_way = |rate: &Complex, defect: &Complex, failure: Option<String>| {
        format!(
            "penta-root: no base found: the search from the real base {} ended at ln b = {}, \
             where the pentation is still {:.3e} from the value and the steps bring it no \
             nearer{}",
            shown(&seed),
            shown(rate),
            DisplayFloat(&cnum::abs(defect, prec)),
            failure.map_or(String::new(), |error| format!(
                " (a base on the way has no pentation: {error})"
            ))
        )
    };
    let mut fine = false;
    let mut steps = 0u32;
    let mut creeping = 0u32;
    loop {
        let search = Search {
            value: z,
            height: h,
            bits,
        };
        let asked = if fine { work } else { coarse };
        // One unit in the last digit of the base; the coarse pentations tell
        // two digits fewer than they have.
        let last = cnum::epsilon(if fine { digits + 1 } else { coarse.max(3) - 2 }, bits);
        // What the pentations of this stage cannot tell from the value.
        let noise = Float::with_val_64(bits, &size * cnum::epsilon(asked.max(2) - 1, bits));
        let mut before: Option<Float> = None;
        loop {
            if cnum::is_zero(&defect) {
                break;
            }
            if !cnum::is_finite(&slope) || cnum::is_zero(&slope) {
                return Err(lost_way(&rate, &defect, None));
            }
            let mut step = Complex::with_val_64(bits, &defect / &slope);
            let mut length = cnum::abs(&step, bits);
            // No step is longer than half a unit of ln b: where the value
            // is far from the pentation of the seed, a whole step would
            // leave the bases for which the slope tells anything.
            let reach = Float::with_val_64(bits, 1) >> 1u32;
            if length > reach {
                step *= Float::with_val_64(bits, &reach / &length);
                length = reach;
            }
            // Secant steps shrink ever faster: the one after this one is at
            // most this one times the ratio of the last two. A step that
            // ends the stage needs no pentation: the next stage, or the
            // verification, makes it.
            let ends = length <= last
                || before.as_ref().is_some_and(|before| {
                    length < *before
                        && Float::with_val_64(bits, &length * &length) <= last.clone() * before
                });
            if ends {
                rate -= step;
                break;
            }
            steps += 1;
            if steps > SEARCH.0 {
                return Err(format!(
                    "penta-root: no base found within {} steps of the search from the real \
                     base {}",
                    SEARCH.0,
                    shown(&seed)
                ));
            }
            let (next, found) = match search.advance(&rate, &defect, &step, asked) {
                Ok(pair) => pair,
                // The pentations tell no nearer base: the end, where this
                // one is as near as they can tell.
                Err(_) if cnum::abs(&defect, bits) <= Float::with_val_64(bits, &noise * 16u32) => {
                    break
                }
                Err(failure) => return Err(lost_way(&rate, &defect, failure)),
            };
            // (a tenth nearer, or the step is one of a search that creeps)
            let nearer = cnum::abs(&found, bits) * 10u32 <= cnum::abs(&defect, bits) * 9u32;
            creeping = if nearer { 0 } else { creeping + 1 };
            if creeping == CREEPING {
                return Err(lost_way(&next, &found, None));
            }
            let moved = Complex::with_val_64(bits, &next - &rate);
            let rise = Complex::with_val_64(bits, &found - &defect);
            if !cnum::is_zero(&rise) {
                slope = rise / &moved;
            }
            report(|| {
                format!(
                    "proot: ln b = {}, the pentation {:.3e} from the value",
                    shown(&next),
                    DisplayFloat(&cnum::abs(&found, bits))
                )
            });
            before = Some(cnum::abs(&moved, bits));
            rate = next;
            defect = found;
        }
        if !fine {
            // The same place with the pentations of the run.
            fine = true;
            defect = search.defect(&rate, work)?;
            continue;
        }
        // A relative error of the pentation is |z| / |slope| of it in ln b.
        let lever = Float::with_val_64(bits, &size / cnum::abs(&slope, bits));
        let lost = digits_of(&lever.ln().max(&Float::new_64(bits)))?;
        match more_digits(digits, lost, work)? {
            None => {
                let base = if rate.imag().is_zero() {
                    real(&Float::with_val_64(bits, rate.real().exp_ref()), bits)
                } else {
                    cnum::checked_exp(&rate, bits)?
                };
                let image = pentate(&base, &Complex::with_val_64(bits, h), bits, work)?;
                let error = distance(&image, &Complex::with_val_64(bits, z), bits);
                let allowed = cnum::abs(&slope, bits) * cnum::epsilon(digits, bits) * 16u32
                    + Float::with_val_64(bits, &size * cnum::epsilon(work - KEPT, bits));
                if !error.is_finite() || error > allowed {
                    return Err(format!(
                        "penta-root: verification failed: the pentation of the result differs \
                         from the value by {:.3e} (allowed {:.3e})",
                        DisplayFloat(&error),
                        DisplayFloat(&allowed)
                    ));
                }
                return Ok(Complex::with_val_64(
                    output_precision(prec, digits, lost)?,
                    base,
                ));
            }
            Some(next) => {
                report(|| format!("proot conditioning: {lost} digits; searching with {next}"));
                work = next;
                bits = prec.max(cnum::checked_digits_to_bits(work)?);
                rate = Complex::with_val_64(bits, &rate);
                slope = Complex::with_val_64(bits, &slope);
                defect = Search {
                    value: z,
                    height: h,
                    bits,
                }
                .defect(&rate, work)?;
            }
        }
    }
}

/// The penta-root: a base `b` with `b^^^h = z`. For a real value above 1
/// and a real height above 0 it is the real base above 1; for a complex
/// value or height, `proot_wide`.
pub fn proot(z: &Complex, h: &Complex, prec: u64, digits: u64) -> Result<Complex, String> {
    check(prec, digits, [z, h])?;
    if cnum::is_one(h) {
        // b^^^1 = b.
        return Ok(Complex::with_val_64(prec, z));
    }
    let real_pair = z.imag().is_zero() && h.imag().is_zero();
    if !real_pair {
        return proot_wide(z, h, prec, digits);
    }
    if !(*z.real() > 1 && *h.real() > 0) {
        return Err(ROOT_DOMAIN.into());
    }
    if let Some(root) = proot_parabolic(z.real(), h.real(), prec, digits)? {
        return Ok(real(&root, prec));
    }
    let mut work = digits
        .checked_add(GUARD_DIGITS)
        .ok_or("penta-root: precision count overflow")?;
    let mut bracket: Option<(Float, Float)> = None;
    loop {
        let bits = prec.max(cnum::checked_digits_to_bits(work)?);
        let (z, h) = (
            Float::with_val_64(bits, z.real()),
            Float::with_val_64(bits, h.real()),
        );
        let ends = match bracket.take() {
            Some((low, high)) => (
                Float::with_val_64(bits, low),
                Float::with_val_64(bits, high),
            ),
            None => base_bracket(&z, &h, bits)?,
        };
        let (rate, slope) = base_rate(&z, &h, &ends, bits, work)?;
        // A relative error of the pentation is 1/slope of it in the base.
        let lost = digits_of(&(-slope.clone().ln()).max(&Float::new_64(bits)))?;
        match more_digits(digits, lost, work)? {
            None => {
                let base = base_of(&rate, bits)?;
                let image = pentate(&real(&base, bits), &real(&h, bits), bits, work)?;
                let error = Float::with_val_64(bits, image.real() - &z).abs();
                let last = cnum::epsilon(digits, bits);
                let allowed = Float::with_val_64(bits, &z * &slope) * last * 16u32
                    + Float::with_val_64(bits, &z * cnum::epsilon(work - KEPT, bits));
                if !error.is_finite() || error > allowed {
                    return Err(format!(
                        "penta-root: verification failed: the pentation of the result differs \
                         from the value by {:.3e} (allowed {:.3e})",
                        DisplayFloat(&error),
                        DisplayFloat(&allowed)
                    ));
                }
                return Ok(real(&base, output_precision(prec, digits, lost)?));
            }
            Some(next) => {
                report(|| format!("proot conditioning: {lost} digits; searching with {next}"));
                bracket = Some(ends);
                work = next;
            }
        }
    }
}

/// Digits of the pentations that bracket a penta-root, and the digits to
/// which the bracket is narrowed with them.
const BRACKET: (u64, u64) = (8, 4);

/// Two values of `ln b` around that of the penta-root, `10^-4` of it apart
/// or closer: a bracket by doubling and halving, then regula falsi with the
/// Illinois correction, on pentations of a few digits. The base `e^(1/e)`
/// inside the bracket becomes one of its ends: the bases just above it,
/// which no solver of the tetration reaches, are then not asked for a root
/// that lies below. Both ends are that base where it is the root.
fn base_bracket(z: &Float, h: &Float, bits: u64) -> Result<(Float, Float), String> {
    let (coarse, width) = BRACKET;
    let narrow = cnum::epsilon(width, bits);
    let show = |stage: &str, rate: &Float| {
        report(|| format!("proot: {stage}, ln b = {:.12}", DisplayFloat(rate)));
    };
    let around = |rate: &Float| {
        let step = Float::with_val_64(bits, rate * &narrow) / 2u32;
        (
            Float::with_val_64(bits, rate - &step),
            Float::with_val_64(bits, rate + &step),
        )
    };
    let at = |rate: &Float| defect_of(rate, h, z, bits, coarse);
    // b^^^h is at least b from the height 1 on and at most b below it: ln z is
    // one end. From the height 2 on it is at least b^b, which is above z for
    // b = e max(ln z, 1).
    let mut first = Float::with_val_64(bits, z.ln_ref());
    if *h >= 2 {
        first = first.max(&Float::with_val_64(bits, 1)).ln() + 1u32;
    }
    let value = at(&first)?;
    if value.is_zero() {
        return Ok(around(&first));
    }
    let mut low = (first.clone(), value.clone());
    let mut high = (first, value);
    if low.1 < 0 {
        loop {
            let rate = Float::with_val_64(bits, &high.0 * 2u32);
            show("bracketing upward", &rate);
            high = (rate.clone(), at(&rate)?);
            if high.1 >= 0 {
                break;
            }
            low = high.clone();
        }
    } else {
        loop {
            let rate = Float::with_val_64(bits, &low.0 / 2u32);
            show("bracketing downward", &rate);
            low = (rate.clone(), at(&rate)?);
            if low.1 <= 0 {
                break;
            }
            high = low.clone();
        }
    }
    let mark = parabolic_rate(bits);
    if low.0 < mark && mark < high.0 {
        show("the base e^(1/e)", &mark);
        let value = at(&mark)?;
        if value.is_zero() {
            return Ok((mark.clone(), mark));
        }
        if value > 0 {
            high = (mark, value);
        } else {
            low = (mark, value);
        }
    }
    // An infinite value above gives no secant: the bracket is halved.
    let mut side = 0i8;
    loop {
        if low.1.is_zero() {
            return Ok(around(&low.0));
        }
        if high.1.is_zero() {
            return Ok(around(&high.0));
        }
        if Float::with_val_64(bits, &high.0 - &low.0) <= Float::with_val_64(bits, &high.0 * &narrow)
        {
            return Ok((low.0, high.0));
        }
        let middle = Float::with_val_64(bits, &low.0 + &high.0) / 2u32;
        let mut rate = if high.1.is_finite() {
            Float::with_val_64(bits, &low.0 * &high.1 - &high.0 * &low.1)
                / Float::with_val_64(bits, &high.1 - &low.1)
        } else {
            middle.clone()
        };
        if !(rate > low.0 && rate < high.0) {
            rate = middle;
        }
        show("bracketed", &rate);
        let value = at(&rate)?;
        if value > 0 {
            high = (rate, value);
            if side == 1 {
                low.1 /= 2u32;
            }
            side = 1;
        } else {
            low = (rate, value);
            if side == -1 && high.1.is_finite() {
                high.1 /= 2u32;
            }
            side = -1;
        }
    }
}

/// `ln b` of the penta-root and the slope of `ln b^^^h` in it there: secant
/// steps from the two ends of the bracket, with pentations of `digits`
/// digits. They stay within one width of the bracket, and on their side of
/// the base `e^(1/e)`.
fn base_rate(
    z: &Float,
    h: &Float,
    ends: &(Float, Float),
    bits: u64,
    digits: u64,
) -> Result<(Float, Float), String> {
    let mark = parabolic_rate(bits);
    let at = |rate: &Float| defect_of(rate, h, z, bits, digits);
    let mut previous = Float::with_val_64(bits, &ends.0);
    let mut rate = Float::with_val_64(bits, &ends.1);
    if previous == rate {
        // The base e^(1/e) was the root to the digits of the bracket: the
        // slope comes from a base below it, where regular iteration works.
        previous = Float::with_val_64(bits, &rate * cnum::epsilon(BRACKET.1, bits));
        previous = Float::with_val_64(bits, &rate - &previous);
    }
    let width = Float::with_val_64(bits, &rate - &previous);
    let mut floor = Float::with_val_64(bits, &previous - &width);
    let mut ceiling = Float::with_val_64(bits, &rate + &width);
    // The steps do not cross the base e^(1/e).
    if previous >= mark {
        floor = floor.max(&mark);
    }
    if rate <= mark {
        ceiling = ceiling.min(&mark);
    }
    let mut previous_defect = at(&previous)?;
    let mut defect = at(&rate)?;
    if !defect.is_finite() {
        // The range of the numbers ends inside the bracket: both points below.
        rate = Float::with_val_64(bits, &previous + &rate) / 2u32;
        defect = at(&rate)?;
        if !defect.is_finite() {
            return Err("penta-root: no finite pentation above the root".into());
        }
    }
    let last = cnum::epsilon(digits, bits);
    let mut slope = Float::with_val_64(bits, &defect - &previous_defect)
        / Float::with_val_64(bits, &rate - &previous);
    while !defect.is_zero() && previous_defect != defect {
        slope = Float::with_val_64(bits, &defect - &previous_defect)
            / Float::with_val_64(bits, &rate - &previous);
        let step = Float::with_val_64(bits, &defect / &slope);
        let next = Float::with_val_64(bits, &rate - &step).clamp(&floor, &ceiling);
        if next == rate {
            break;
        }
        report(|| format!("proot: refining, ln b = {:.20}", DisplayFloat(&next)));
        let small = step.clone().abs() <= Float::with_val_64(bits, &next * &last);
        let next_defect = at(&next)?;
        if !next_defect.is_finite() || next_defect.clone().abs() >= defect.clone().abs() {
            break;
        }
        previous = std::mem::replace(&mut rate, next);
        previous_defect = std::mem::replace(&mut defect, next_defect);
        if small {
            break;
        }
    }
    if !(slope.is_finite() && slope > 0) {
        return Err("penta-root: the pentation does not grow with the base at the root".into());
    }
    Ok((rate, slope))
}

#[cfg(test)]
mod tests {
    use rug::ops::Pow;

    use super::*;

    fn float(text: &str, prec: u64) -> Float {
        cnum::parse_float(text, prec).unwrap()
    }

    /// `|a - b| <= 10^-digits |b|`.
    fn close(a: &Float, b: &Float, digits: u64) -> bool {
        let prec = a.prec_64().max(b.prec_64());
        Float::with_val_64(prec, a - b).abs()
            <= Float::with_val_64(prec, b.abs_ref()) * cnum::epsilon(digits, prec)
    }

    #[test]
    fn the_root_of_an_increasing_function_is_bracketed() {
        let prec = cnum::digits_to_bits(40);
        let floor = cnum::epsilon(38, prec);
        let number = |n: i32| Float::with_val_64(prec, n);
        let mut square =
            |x: &Float| -> Result<Float, String> { Ok(Float::with_val_64(prec, x * x) - 2u32) };
        let found = root(
            &mut square,
            (number(1), number(-1)),
            (number(2), number(2)),
            &floor,
            prec,
        )
        .unwrap();
        assert!(close(&found, &number(2).sqrt(), 37), "{found}");
        // x^9 - 10^-9: flat at one end, where the secant alone creeps.
        let small = float("1e-9", prec);
        let mut evaluations = 0;
        let mut ninth = |x: &Float| -> Result<Float, String> {
            evaluations += 1;
            Ok(Float::with_val_64(prec, x.pow(9u32)) - &small)
        };
        let found = root(
            &mut ninth,
            (number(0), Float::with_val_64(prec, -&small)),
            (number(1), Float::with_val_64(prec, 1u32 - &small)),
            &floor,
            prec,
        )
        .unwrap();
        assert!(close(&found, &float("0.1", prec), 36), "{found}");
        assert!(evaluations < 300, "{evaluations} evaluations");
        // A root at which the function is zero, and an error on the way.
        let mut line = |x: &Float| -> Result<Float, String> { Ok(x.clone() - 0.5) };
        let found = root(
            &mut line,
            (number(0), float("-0.5", prec)),
            (number(1), float("0.5", prec)),
            &floor,
            prec,
        )
        .unwrap();
        assert_eq!(found, 0.5);
        let mut failing = |_: &Float| -> Result<Float, String> { Err("no value".into()) };
        let error = root(
            &mut failing,
            (number(0), number(-1)),
            (number(1), number(1)),
            &floor,
            prec,
        )
        .unwrap_err();
        assert_eq!(error, "no value");
    }

    #[test]
    fn the_poincare_series_of_a_known_function() {
        // t -> 2t + t^2 has P(w) = e^w - 1: P(2w) = 2 P(w) + P(w)^2, so the
        // coefficients are 1/n!.
        let prec = cnum::digits_to_bits(40);
        let mut taylor = vec![Float::new_64(prec); 64];
        taylor[1] = Float::with_val_64(prec, 2);
        taylor[2] = Float::with_val_64(prec, 1);
        let series = poincare(&taylor, &Float::with_val_64(prec, 1), prec).unwrap();
        // It ends where 1/n! has left the precision, not with the table.
        assert!(series.len() > 30 && series.len() < 60, "{}", series.len());
        assert!(series[0].is_zero());
        let mut factorial = Float::with_val_64(prec, 1);
        for (n, coefficient) in series.iter().enumerate().skip(1) {
            factorial *= Integer::from(n);
            let expected = Float::with_val_64(prec, 1) / &factorial;
            assert!(close(coefficient, &expected, 36), "p_{n} = {coefficient}");
        }
        // A fixed point that is not hyperbolic has no such series.
        taylor[1] = Float::with_val_64(prec, 1);
        assert!(poincare(&taylor, &Float::with_val_64(prec, 1), prec).is_err());
    }

    #[test]
    fn a_chain_of_steps_measures_the_growth_of_its_errors() {
        let prec = cnum::digits_to_bits(40);
        let number = |n: i32| real(&Float::with_val_64(prec, n), prec);
        // Squaring doubles a relative error: four squarings multiply it by 16,
        // and an error made on the way grows by no more.
        let square = |z: &Complex, _: bool| -> Result<Complex, String> {
            Ok(Complex::with_val_64(prec, z * z))
        };
        let climbed = climb(&square, &number(3), &Integer::from(4), false, prec).unwrap();
        assert_eq!(climbed.value, 43_046_721);
        let sixteen = Float::with_val_64(prec, 16).ln();
        assert!(close(&climbed.from_start, &sixteen, 12));
        let eighty = Float::with_val_64(prec, 80).ln();
        assert!(close(&climbed.worst, &eighty, 12));
        // The whole numbers of a whole base are exact: nothing grows.
        let climbed = climb(&square, &number(3), &Integer::from(4), true, prec).unwrap();
        assert_eq!(climbed.value, 43_046_721);
        assert!(climbed.from_start.is_infinite() && climbed.from_start.is_sign_negative());
        assert!(close(&climbed.worst, &Float::with_val_64(prec, 5).ln(), 30));
        // An orbit that repeats is not walked period by period.
        let negate = |z: &Complex, _: bool| -> Result<Complex, String> {
            Ok(Complex::with_val_64(prec, -z))
        };
        let steps = Integer::from(10).pow(30u32) + 1u32;
        let climbed = climb(&negate, &number(1), &steps, false, prec).unwrap();
        assert_eq!(climbed.value, -1);
        // No step at all leaves the start.
        let climbed = climb(&square, &number(3), &Integer::new(), false, prec).unwrap();
        assert_eq!(climbed.value, 3);
        assert!(climbed.from_start.is_zero());
        // An error of a step is the error of the chain.
        let failing = |_: &Complex, _: bool| -> Result<Complex, String> { Err("no value".into()) };
        assert!(climb(&failing, &number(3), &Integer::from(2), false, prec).is_err());
    }

    #[test]
    fn digits_follow_the_conditioning() {
        let prec = cnum::digits_to_bits(20);
        // A result keeps six digits of its guard behind it.
        assert_eq!(more_digits(20, 5, 36).unwrap(), None);
        assert_eq!(more_digits(20, 10, 36).unwrap(), None);
        assert_eq!(more_digits(20, 11, 36).unwrap(), Some(47));
        assert!(more_digits(u64::MAX - 3, 5, 36).is_err());
        assert_eq!(digits_of(&Float::with_val_64(prec, 50).ln()).unwrap(), 2);
        assert_eq!(digits_of(&Float::with_val_64(prec, -3)).unwrap(), 0);
        assert!(digits_of(&Float::with_val_64(prec, Special::Infinity)).is_err());
        assert!(digits_of(&Float::with_val_64(prec, Special::Nan)).is_err());
        assert_eq!(output_precision(prec, 20, 12).unwrap(), prec);
        assert!(output_precision(prec, 20, 13).unwrap() > prec);
        // The place of the fixed point: b^-2 from -2 for a large base, ln b
        // from -1 for a base next to 1.
        for (base, digits) in [
            ("2.718281828", 1),
            ("1.5", 1),
            ("20", 3),
            ("3e40", 81),
            ("1.0003", 4),
            ("1.0000000003", 10),
        ] {
            assert_eq!(reserve(&float(base, prec), prec).unwrap(), digits, "{base}");
        }
        assert_eq!(first_digits(&float("20", prec), 20).unwrap(), 39);
    }

    #[test]
    fn the_tetration_at_its_fixed_point() {
        let digits = 25;
        let prec = cnum::digits_to_bits(digits);
        // A base of the theta mapping, and one of regular iteration.
        for (base, solved) in [("2", true), ("1.3", false)] {
            let tower = Tower::new(&float(base, prec), prec, digits, 0).unwrap();
            assert_eq!(tower.solved.is_some(), solved, "{base}");
            let fixed = fixed_point(&tower).unwrap();
            assert!(fixed > -2 && fixed < -1, "{base}: {fixed}");
            assert!(close(
                &tower.real_value(&fixed).unwrap(),
                &fixed,
                digits - 2
            ));
            let radius = Float::with_val_64(prec, &fixed + 2u32) / 4u32;
            let series = taylor(&tower, &fixed, &radius).unwrap();
            assert!(series.len().is_power_of_two());
            assert!(close(&series[0], &fixed, digits - 3), "{base}");
            assert!(series[1] > 1, "{base}: slope {}", series[1]);
            // The series half a radius from the point, against the function.
            let step = Float::with_val_64(prec, &radius / 2u32);
            let mut sum = Float::new_64(prec);
            for coefficient in series.iter().rev() {
                sum = sum * &step + coefficient;
            }
            let direct = tower
                .real_value(&Float::with_val_64(prec, &fixed + &step))
                .unwrap();
            assert!(close(&sum, &direct, digits - 3), "{base}: {sum} {direct}");
            // The tower of the dispatcher at a complex height.
            let height = Complex::with_val_64(prec, (float("0.5", prec), float("0.25", prec)));
            let through = tower.value(&height, true).unwrap();
            let direct =
                dispatch::tetrate(&real(&float(base, prec), prec), &height, prec, digits).unwrap();
            assert!(distance(&through, &direct, prec) < cnum::epsilon(digits - 3, prec));
        }
    }

    #[test]
    fn the_constants_of_the_natural_pentation() {
        // Kouznetsov (2014), formulas (15), (21) and (26), prints
        // L = -1.85035452902718, k = ln lambda = 1.86573322821 and
        // x5 = ln(c)/k = 2.24817451898 for the base e; his tetration has
        // about ten digits there. The long values are those of an mpmath
        // prototype (176 points on the circle, 60 digits).
        let digits = 30;
        let prec = cnum::digits_to_bits(digits);
        let e = Float::with_val_64(prec, 1).exp();
        let state = Regular::new(&e, prec, digits).unwrap();
        let wide = state.prec;
        for (name, found, long, printed, agreeing) in [
            (
                "L",
                state.fixed.clone(),
                "-1.85035452902718141848344595029103446331438892",
                "-1.85035452902718",
                14,
            ),
            (
                "k",
                state.rate.clone(),
                "1.865733228135866779335452286050253781412942",
                "1.86573322821",
                10,
            ),
            (
                "x5",
                state.unit.clone().ln() / &state.rate,
                "2.24817451872871441120746997305022678395085518",
                "2.24817451898",
                9,
            ),
            (
                "lambda",
                state.lambda.clone(),
                "6.46067129568183939020882833984380696707305511",
                "6.460671295",
                9,
            ),
            (
                "c",
                state.unit.clone(),
                "66.3201585987318626304566017574843890293993219",
                "66.32015859",
                9,
            ),
        ] {
            assert!(close(&found, &float(long, wide), 25), "{name} = {found}");
            assert!(
                close(&found, &float(printed, wide), agreeing),
                "{name} = {found}"
            );
        }
        // P(c) = 1 and P(c/lambda) = 0, by the series or by tetrations.
        let (one, _) = state.value(&Complex::new_64(wide)).unwrap();
        assert!(distance(&one, &cnum::one(wide), wide) < cnum::epsilon(25, wide));
        let (zero, _) = state.value(&Complex::with_val_64(wide, (-1, 0))).unwrap();
        assert!(cnum::abs(&zero, wide) < cnum::epsilon(25, wide));
        // The height of a value, and the value of that height.
        let target = Complex::with_val_64(wide, (float("0.5", wide), float("0.75", wide)));
        let (height, _) = state.height(&target).unwrap();
        let (back, _) = state.value(&height).unwrap();
        assert!(distance(&back, &target, wide) < cnum::epsilon(24, wide));
        state.verify(&height, &target, 20, "test").unwrap();
        let wrong = Complex::with_val_64(wide, &height + cnum::epsilon(15, wide));
        assert!(state.verify(&wrong, &target, 20, "test").is_err());
    }
}
