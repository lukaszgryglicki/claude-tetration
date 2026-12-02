//! Phase-20 verification: pentation `b^^^h` with its two inverses
//! (`src/pentation.rs`, README section 6.12), and zeration.
//!
//! The references of `t2001`, `t2002` and `t2006` come from an independent
//! implementation of the same definition in mpmath at 60 digits: the fixed
//! point of `b^^x` by a secant, the Taylor coefficients there by the
//! trapezoid rule on a circle of 176 points, the Poincare series from them,
//! its normalization from the backward orbit of 1 and, for `t2006`, heights
//! from the backward orbit under the super-logarithm. The tetration in it is
//! the `tet` program as it was before this module, run as a black box.
//! `t2003` holds the pentation against the tetration of this crate, and
//! `t2004` against the constants that Kouznetsov printed in 2014.
//!
//! The references of `t2013` and `t2016`, for the bases that are no real
//! numbers above 1, come from a second independent implementation in mpmath
//! at 25 digits: the backward orbit of -1 under the super-logarithm, the
//! fixed point of `b^^z` that it approaches by a secant from its last
//! points, the Taylor coefficients there by the trapezoid rule on a circle
//! of 64 points, the Poincare series from them, and its normalization from
//! that orbit. The tetration and the super-logarithm in it are the `tet`
//! program, run as a black box.

use std::process::{Command, Output};

use rug::{Complex, Float};

use tetration::{cnum, pentation};

type Pair = (String, String);

/// The bits with which the tests compare numbers.
fn wide() -> u64 {
    cnum::digits_to_bits(130)
}

fn number(re: &str, im: &str) -> Complex {
    let prec = wide();
    let part = |text: &str| cnum::parse_float(text, prec).unwrap_or_else(|error| panic!("{error}"));
    Complex::with_val_64(prec, (part(re), part(im)))
}

fn value(pair: &Pair) -> Complex {
    number(&pair.0, &pair.1)
}

/// The number that an expression stands for.
fn written(text: &str) -> Complex {
    tetration::expression::complex(text, wide()).unwrap_or_else(|error| panic!("{error}"))
}

/// `|a - b| <= 10^-digits |b|`.
fn agree(a: &Complex, b: &Complex, digits: u64) -> bool {
    let prec = wide();
    let gap = cnum::abs(&Complex::with_val_64(prec, a - b), prec);
    gap <= cnum::abs(b, prec) * cnum::epsilon(digits, prec)
}

fn pen(digits: &str, base: &str, height: &str) -> Pair {
    tetration::pentate_complex_str(digits, base, height)
        .unwrap_or_else(|error| panic!("{base}^^^({height}): {error}"))
}

fn plog(digits: &str, base: &str, value: &str) -> Pair {
    tetration::plog_complex_str(digits, base, value)
        .unwrap_or_else(|error| panic!("plog({base}, {value}): {error}"))
}

fn proot(digits: &str, value: &str, height: &str) -> Pair {
    tetration::proot_complex_str(digits, value, height)
        .unwrap_or_else(|error| panic!("proot({value}, {height}): {error}"))
}

/// The two parts of a number as one argument.
fn joined(pair: &Pair) -> String {
    format!("({}) + ({})*i", pair.0, pair.1)
}

fn tet(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tet"))
        .args(arguments)
        .env_remove("SILENT")
        .output()
        .expect("failed to spawn tet binary")
}

fn printed(out: &Output) -> Pair {
    let text = String::from_utf8_lossy(&out.stdout);
    let mut lines = text.lines();
    let mut next = || lines.next().unwrap_or("").to_string();
    (next(), next())
}

fn check_references(rows: &[(&str, &str, &str, &str)]) {
    for (base, height, re, im) in rows {
        let found = pen("35", base, height);
        assert!(
            agree(&value(&found), &number(re, im), 34),
            "{base}^^^({height}) = {found:?}"
        );
        // A real height has a real value.
        assert_eq!(found.1 == "0", *im == "0", "{base}^^^({height})");
    }
}

#[test]
fn t2001_values_equal_the_independent_references() {
    // The bases e, 2 and 10, whose tetration is the theta mapping: real
    // heights on both sides of 0 and far below it, complex heights.
    check_references(&[
        (
            "e",
            "-0.25-1i",
            "0.6787413778346248742205325950587165124562",
            "-0.9034401993504250099243440381080772086755",
        ),
        (
            "e",
            "-0.5",
            "0.4910543386356481974128179471452718984517",
            "0",
        ),
        (
            "e",
            "-1.5+2i",
            "-0.2002971068211766221782387783287286168262",
            "-1.72356892441395402895869128864386916692",
        ),
        (
            "e",
            "-10",
            "-1.850354005584711078364301743812908365708",
            "0",
        ),
        ("e", "-3", "-1.636358354286028979629068090748933995138", "0"),
        ("e", "0.1", "1.111293699055735350521171538977579181048", "0"),
        (
            "e",
            "0.25",
            "1.289496125041699203670946895902744526338",
            "0",
        ),
        ("e", "0.5", "1.632324740436063118476195155300894032216", "0"),
        (
            "e",
            "0.5+0.5i",
            "1.466850015005399202585353242839470564123",
            "0.6929707158326104838904443901509353890373",
        ),
        (
            "e",
            "1.25",
            "3.836491427555076919416357969813222676286",
            "0",
        ),
        ("e", "1.5", "6.485736064239334767171100085059434433363", "0"),
        (
            "2",
            "-0.25-1i",
            "0.8350181301793410132963907136378384704025",
            "-0.9253925151925882285046528984198382600035",
        ),
        (
            "2",
            "-0.5",
            "0.5165440385755891574334433138806325412254",
            "0",
        ),
        (
            "2",
            "-1.5+2i",
            "-0.5675440051705412048917181767450537048404",
            "-3.926744200540207639689944149165127369588",
        ),
        (
            "2",
            "-10",
            "-1.743906966029054612798286290811777840572",
            "0",
        ),
        ("2", "-3", "-1.546263742337514634958172202893345263766", "0"),
        ("2", "0.1", "1.094302817793240504947599936362599091282", "0"),
        (
            "2",
            "0.25",
            "1.235717547546974022474670862755781342243",
            "0",
        ),
        ("2", "0.5", "1.47488043856825875929736569012516651974", "0"),
        (
            "2",
            "0.5+0.5i",
            "1.454024453677117716826578659768915394846",
            "0.4745346291004689831408158737561338723252",
        ),
        (
            "2",
            "1.25",
            "2.315557767772616082218684710859615511497",
            "0",
        ),
        ("2", "1.5", "2.702890571460153095652578580051224991404", "0"),
        ("2", "2.5", "8.982764244984798637095030153759289543848", "0"),
        (
            "10",
            "-0.25-1i",
            "0.4967105972044828582380241571493890705086",
            "0.6838704998310986241351956940863723653407",
        ),
        (
            "10",
            "-0.5",
            "0.4382268702542263127330032472590555997846",
            "0",
        ),
        (
            "10",
            "-1.5+2i",
            "-0.4456642822786267656794746928498049830123",
            "0.1638790321763424401307652033218109207929",
        ),
        (
            "10",
            "-10",
            "-1.985877443674838448952963105442787282986",
            "0",
        ),
        (
            "10",
            "-3",
            "-1.864021142921666085648952861471035907466",
            "0",
        ),
        (
            "10",
            "0.1",
            "1.155067775472411104742617677575150238951",
            "0",
        ),
        (
            "10",
            "0.25",
            "1.44193260053297179692118890359955399457",
            "0",
        ),
        (
            "10",
            "0.5",
            "2.184440090244776180138869138742953414448",
            "0",
        ),
        (
            "10",
            "0.5+0.5i",
            "1.254009476743853743466488449626517298686",
            "1.287679260305342966925871110313287500393",
        ),
        (
            "10",
            "1.25",
            "158.710287787651772157469578721055577746",
            "0",
        ),
        (
            "10",
            "1.5",
            "231965270177775547390812.4689604036654482",
            "0",
        ),
    ]);
}

#[test]
fn t2002_bases_with_three_real_fixed_points() {
    // Below 1.6353 the tetration has two more real fixed points, and the
    // pentation rises to the lower of them; sqrt(2) is a base of regular
    // iteration, 1.5 one of the theta mapping.
    check_references(&[
        (
            "sqrt(2)",
            "-0.25-1i",
            "1.236066131412557888289276671879930289",
            "-0.8851355923374608412232241003738224577075",
        ),
        (
            "sqrt(2)",
            "-0.5",
            "0.5656029294812598453066932839009745780778",
            "0",
        ),
        (
            "sqrt(2)",
            "-1.5+2i",
            "-5.088514763967535337532243222090686912868",
            "-0.06432795929937126949035487741046509051513",
        ),
        (
            "sqrt(2)",
            "-10",
            "-1.545903533555078200172264558804972066421",
            "0",
        ),
        (
            "sqrt(2)",
            "-3",
            "-1.412644439603005848008034103467874551703",
            "0",
        ),
        (
            "sqrt(2)",
            "0.1",
            "1.06639887573476638804399417811312296856",
            "0",
        ),
        (
            "sqrt(2)",
            "0.5",
            "1.269409817176368553157660718112888829063",
            "0",
        ),
        (
            "sqrt(2)",
            "0.5+0.5i",
            "1.331872626178912442559394960034167176959",
            "0.1877329615499511192073322491756626221691",
        ),
        (
            "sqrt(2)",
            "1.5",
            "1.485913931204766744177638080471102211724",
            "0",
        ),
        (
            "sqrt(2)",
            "2.5",
            "1.535771751198378922039800147599932795198",
            "0",
        ),
        (
            "1.5",
            "-0.25-1i",
            "1.132254362955176980133683671496717485135",
            "-0.9075257935865263577250145528888270601274",
        ),
        (
            "1.5",
            "-0.5",
            "0.5544940165482014620225033911608993253372",
            "0",
        ),
        (
            "1.5",
            "-1.5+2i",
            "-8.574699837606161546140150898384091939736",
            "0.6576245695270306666619516007188201653531",
        ),
        (
            "1.5",
            "-10",
            "-1.586726545137752393457176013161303901713",
            "0",
        ),
        (
            "1.5",
            "-3",
            "-1.438861085645857056275493695253975130557",
            "0",
        ),
        (
            "1.5",
            "0.1",
            "1.072200352985551842169636216103410084563",
            "0",
        ),
        (
            "1.5",
            "0.5",
            "1.307207036618180752091718147310036382259",
            "0",
        ),
        (
            "1.5",
            "0.5+0.5i",
            "1.365042220829544056348432445047925509824",
            "0.2374047921421928307179682400652824808981",
        ),
        (
            "1.5",
            "1.5",
            "1.614691143175365829596931310141206668213",
            "0",
        ),
        (
            "1.5",
            "2.5",
            "1.71858642633014065655877298634248749777",
            "0",
        ),
    ]);
    // A high tower has reached the fixed point that it rises to, and says so
    // without walking the heights one by one.
    for base in ["1.5", "1.2"] {
        let limit = pen("25", base, "1e6");
        assert_eq!(pen("25", base, "1e30"), limit, "{base}");
        let image = tetration::tetrate_str("25", base, "0", &limit.0, "0").unwrap();
        assert!(
            agree(&value(&image), &value(&limit), 23),
            "{base}: {limit:?}"
        );
    }
    // Nothing above it is a value of the pentation.
    for (base, above) in [("1.5", "1.8"), ("1.5", "10"), ("1.2", "1.25")] {
        let error = tetration::plog_complex_str("20", base, above).unwrap_err();
        assert!(
            error.contains("does not come to the fixed point"),
            "plog({base}, {above}): {error}"
        );
    }
}

#[test]
fn t2003_the_functional_equation_and_the_towers() {
    // b^^^(h+1) = b^^(b^^^h) with the tetration of this crate. The inner
    // pentation has more digits: the tetration multiplies its error.
    for (base, height, above) in [
        ("2", "0.5", "1.5"),
        ("2", "2.1", "3.1"),
        ("e", "-0.75", "0.25"),
        ("e", "0.25+0.5i", "1.25+0.5i"),
        ("10", "0.3", "1.3"),
        ("1.3", "-2.5", "-1.5"),
        ("1.3", "7.5", "8.5"),
        ("sqrt(2)", "0.5-2i", "1.5-2i"),
        ("1.01", "0.5", "1.5"),
        ("100", "-0.5", "0.5"),
        ("eta", "0.5", "1.5"),
        ("1.6", "-0.5", "0.5"),
    ] {
        let inner = pen("45", base, height);
        let expected = tetration::tetrate_str("40", base, "0", &inner.0, &inner.1)
            .unwrap_or_else(|error| panic!("{base}^^{inner:?}: {error}"));
        let found = pen("28", base, above);
        assert!(
            agree(&value(&found), &value(&expected), 27),
            "{base}^^^({above}) = {found:?}, {expected:?}"
        );
    }
    // Whole heights from -2 on are the tower, for every base: -1, 0, 1, b,
    // and then tetrations of the base, each on top of the last.
    for base in [
        "2", "e", "eta", "1.2", "0.5", "1e-3", "1e3", "-1.5", "i", "1.5+0.5i",
    ] {
        for (height, expected) in [("-2", "-1"), ("-1", "0"), ("0", "1")] {
            let found = pen("25", base, height);
            assert_eq!(value(&found), written(expected), "{base}^^^{height}");
        }
        let first = pen("25", base, "1");
        assert!(agree(&value(&first), &written(base), 24), "{base}^^^1");
        // The same failure, or the same value.
        let second = tetration::tetrate_complex_str("25", base, base);
        let found = tetration::pentate_complex_str("25", base, "2");
        match (&found, &second) {
            (Ok(found), Ok(second)) => {
                assert!(agree(&value(found), &value(second), 23), "{base}^^^2");
            }
            (Err(_), Err(_)) => {}
            _ => panic!("{base}^^^2 = {found:?}, {base}^^{base} = {second:?}"),
        }
    }
    for base in ["1.2", "eta", "0.5", "i", "1.5+0.5i"] {
        let second = tetration::tetrate_complex_str("40", base, base).unwrap();
        let third = tetration::tetrate_complex_str("30", base, &joined(&second)).unwrap();
        let found = pen("25", base, "3");
        assert!(agree(&value(&found), &value(&third), 23), "{base}^^^3");
    }
    // A whole base keeps the whole numbers of its tower, however long.
    for (base, height, tower) in [
        ("2", "3", "65536"),
        ("3", "2", "7625597484987"),
        ("2", "2", "4"),
        ("1", "9", "1"),
        ("0", "2", "1"),
        ("0", "3", "0"),
    ] {
        let found = pen("60", base, height);
        assert_eq!(value(&found), written(tower), "{base}^^^{height}");
    }
    // Beyond the range of the numbers it is an error that names the step.
    for (base, height) in [("2", "4"), ("10", "2"), ("e", "2.5"), ("3", "3")] {
        let error = tetration::pentate_complex_str("20", base, height).unwrap_err();
        assert!(
            error.starts_with("pentation: tetration") && error.contains("overflow"),
            "{base}^^^{height}: {error}"
        );
    }
    // The bases 0 and 1 have no heights below 0, and a singular height of
    // the tetration is one of the pentation.
    for (base, height) in [("0", "-1"), ("1", "-2")] {
        let error = tetration::pentate_complex_str("20", base, height).unwrap_err();
        assert!(error.contains("no heights below 0"), "{error}");
    }
    assert!(tetration::pentate_complex_str("20", "-2", "2").is_err());
}

#[test]
fn t2004_the_natural_pentation_of_kouznetsov() {
    // Kouznetsov, "Evaluation of holomorphic ackermanns" (2014), formulas
    // (15), (21) and (26), for the base e: pen(z) = F(x5 + z) with
    // F(z) = L + exp(kz) + ..., L = -1.85035452902718, k = 1.86573322821,
    // x5 = 2.24817451898. The longer numbers are those of the prototype.
    let prec = wide();
    let long = |text: &str| cnum::parse_float(text, prec).unwrap();
    let limit = long("-1.85035452902718141848344595029103446331438892");
    let rate = long("1.865733228135866779335452286050253781412942");
    let offset = long("2.24817451872871441120746997305022678395085518");
    // The limit as the height falls: at -60 the pentation is 2e-47 from it.
    let low = value(&pen("40", "e", "-60"));
    assert!(low.imag().is_zero());
    let near = |a: &Float, b: &Float, digits: u64| {
        Float::with_val_64(prec, a - b).abs()
            <= Float::with_val_64(prec, b.abs_ref()) * cnum::epsilon(digits, prec)
    };
    assert!(near(low.real(), &limit, 39), "{low}");
    assert!(near(low.real(), &long("-1.85035452902718"), 14), "{low}");
    // It is approached like exp(k (x5 + h)): at the height -20 the next
    // term of F is 3e-15 of that.
    let at = value(&pen("40", "e", "-20"));
    let gap = Float::with_val_64(prec, at.real() - &limit);
    let approach = |rate: &Float, offset: &Float| {
        let exponent = Float::with_val_64(prec, offset - 20u32) * rate;
        Float::with_val_64(prec, &gap / exponent.exp()) - 1u32
    };
    let defect = approach(&rate, &offset).abs();
    assert!(defect < cnum::epsilon(13, prec), "{defect}");
    let defect = approach(&long("1.86573322821"), &long("2.24817451898")).abs();
    assert!(defect < cnum::epsilon(8, prec), "{defect}");
    // The period 2 pi i / k.
    let period = format!("2*pi*i/{rate}");
    let half = value(&pen("30", "e", "0.5"));
    for height in [format!("0.5+{period}"), format!("0.5-3*{period}")] {
        let found = value(&pen("30", "e", &height));
        assert!(agree(&found, &half, 28), "{height}: {found}");
    }
    // Half a period above the real heights lies a second real line, left
    // of the height where the pentation falls to minus infinity: there it
    // takes the real values below L.
    let turned = format!("pi/{rate}");
    for target in ["-5", "-2", "-1.9"] {
        let height = plog("30", "e", target);
        assert!(
            agree(&number(&height.1, "0"), &written(&turned), 28),
            "plog(e, {target}) = {height:?}"
        );
        let back = pen("25", "e", &joined(&height));
        assert!(agree(&value(&back), &number(target, "0"), 23), "{back:?}");
    }
}

#[test]
fn t2005_every_precision_gives_the_same_number() {
    let reference = number("1.632324740436063118476195155300894032216", "0");
    let mut longest: Option<Complex> = None;
    for digits in [80u64, 50, 25, 12, 5, 2, 1] {
        let found = pen(&digits.to_string(), "e", "0.5");
        // As many digits as were asked, and no more.
        let shown = found.0.replace(['.', '-'], "");
        assert_eq!(shown.len() as u64, digits, "{found:?}");
        let found = value(&found);
        assert!(agree(&found, &reference, digits.min(40) - 1), "{digits}");
        if let Some(longest) = &longest {
            assert!(agree(&found, longest, digits - 1), "{digits}");
        } else {
            longest = Some(found);
        }
    }
    assert_eq!(pen("1", "e", "0.5").0, "2");
    // A base of regular iteration, where a value costs little.
    let long = value(&pen("200", "1.3", "0.5"));
    for digits in [100u64, 30, 8] {
        let found = value(&pen(&digits.to_string(), "1.3", "0.5"));
        assert!(agree(&found, &long, digits - 1), "{digits}");
    }
    // Four real numbers are the two complex ones.
    assert_eq!(
        tetration::pentate_str("25", "e", "0", "0.5", "0.5").unwrap(),
        pen("25", "e", "0.5+0.5i")
    );
    assert_eq!(
        tetration::plog_str("25", "2", "0", "65536", "0").unwrap(),
        plog("25", "2", "65536")
    );
    assert_eq!(
        tetration::proot_str("25", "3", "-2", "1", "0").unwrap(),
        proot("25", "3-2i", "1")
    );
    assert!(tetration::pentate_str("25", "e", "0", "0.5", "i").is_err());
    assert!(tetration::pentate_complex_str("0", "e", "0.5").is_err());
}

#[test]
fn t2006_the_penta_logarithm() {
    // The references: real values above and below the fixed point (the
    // second have the imaginary part pi/k), complex values.
    for (base, target, re, im) in [
        (
            "e",
            "-0.5+0.25i",
            "-1.491489174871176841413688538327701493",
            "0.242870767331982889906728699940177677",
        ),
        (
            "e",
            "-5",
            "-2.335908865650280346611542251664700776",
            "1.683838078356299490118732035829208814",
        ),
        ("e", "0.5", "-0.4908641800533541107071435874564783941", "0"),
        ("e", "1000", "1.983691429521826231991599606217027605", "0"),
        (
            "e",
            "2+3i",
            "1.534489300177310275902341207615297528",
            "0.5297707496774339802104111684629542535",
        ),
        (
            "2",
            "-0.5+0.25i",
            "-1.465912804128345754111093835699067368",
            "0.2395283380559356619750355691723562724",
        ),
        (
            "2",
            "-5",
            "-2.033165866792464063006758061543671125",
            "1.911851215321451518141993106602704617",
        ),
        ("2", "0.5", "-0.5165596407677442243085975172848804411", "0"),
        ("2", "1000", "2.936877303987876433002287672366616449", "0"),
        (
            "2",
            "2+3i",
            "2.610824507132592643193092815258864379",
            "0.7447213793099488984254250415638259268",
        ),
        (
            "10",
            "-0.5+0.25i",
            "-1.562759901766219257515925058223188213",
            "0.2459646090908310497356387260912377168",
        ),
        (
            "10",
            "-5",
            "-2.677673800125200317992289917852152484",
            "0.9169768979538831196377199564859295764",
        ),
        ("10", "0.5", "-0.4348424322467083869427782076611974347", "0"),
        ("10", "1000", "1.312465741704730033583249504476543326", "0"),
        (
            "10",
            "2+3i",
            "0.8711772424926660950975818372636820115",
            "0.3377055464600250449302810630668124016",
        ),
    ] {
        let found = plog("33", base, target);
        assert!(
            agree(&value(&found), &number(re, im), 32),
            "plog({base}, {target}) = {found:?}"
        );
    }
    // The values of the tower have its heights, whatever the base.
    for base in ["2", "e", "1.2", "eta", "1e6"] {
        for (target, height) in [("1", "0"), ("0", "-1"), ("-1", "-2"), (base, "1")] {
            let found = plog("25", base, target);
            assert_eq!(value(&found), written(height), "plog({base}, {target})");
        }
    }
    assert!(agree(&value(&plog("25", "2", "65536")), &written("3"), 24));
    // The height of a value of the pentation is the height it was taken at.
    for (base, height) in [
        ("2", "0.5"),
        ("e", "-0.5"),
        ("e", "0.5+0.5i"),
        ("10", "1.25"),
        ("1.3", "4.75"),
        ("1.3", "-6.5"),
        ("eta", "2.5"),
        ("2", "-1+0.7i"),
    ] {
        let target = pen("40", base, height);
        let found = plog("25", base, &joined(&target));
        assert!(
            agree(&value(&found), &written(height), 23),
            "plog({base}, {base}^^^({height})) = {found:?}"
        );
    }
    // A complex value whose backward orbit turns away from the fixed point
    // before it comes to it.
    let height = plog("25", "e", "3i");
    let back = pen("25", "e", &joined(&height));
    assert!(agree(&value(&back), &written("3i"), 23), "{back:?}");
    // What has no height says why.
    for (base, target, reason) in [
        ("1.2", "1.5", "b^^x stays below"),
        ("e", "-1e30", "too far below zero"),
        ("i", "2", "reaches no fixed point of b^^z"),
        (
            "1",
            "2",
            "the bases 0 and 1 have the tower of the whole heights only",
        ),
    ] {
        let error = tetration::plog_complex_str("20", base, target).unwrap_err();
        assert!(error.contains(reason), "plog({base}, {target}): {error}");
    }
}

#[test]
fn t2007_the_penta_root_of_a_tower() {
    // b^^^2 = b^^b and b^^^3 = b^^(b^^b).
    for (target, height, base) in [
        ("4", "2", "2"),
        ("65536", "3", "2"),
        ("7625597484987", "2", "3"),
    ] {
        let found = proot("20", target, height);
        assert!(
            agree(&value(&found), &written(base), 19),
            "proot({target}, {height}) = {found:?}"
        );
        assert_eq!(found.1, "0");
    }
    // A root that is no whole number: b^^b = 27.
    let found = proot("20", "27", "2");
    let image = tetration::tetrate_str("20", &found.0, "0", &found.0, "0").unwrap();
    assert!(agree(&value(&image), &written("27"), 17), "{found:?}");
    assert!(found.0.starts_with("2.42665719608366758"), "{found:?}");
    // The height 1 gives the value back, whatever it is.
    for target in ["7", "0.5", "3-2i", "-4"] {
        assert_eq!(value(&proot("20", target, "1")), written(target));
    }
    // A value that is not real has a complex base: here b^^b = 2 + i.
    let root = proot("20", "2+i", "2");
    assert!(
        agree(
            &value(&root),
            &number("1.7688763028835199459", "0.28895596521754457450"),
            18
        ),
        "{root:?}"
    );
    let tower = tetration::tetrate_complex_str("20", &joined(&root), &joined(&root)).unwrap();
    assert!(agree(&value(&tower), &written("2+i"), 17), "{tower:?}");
    // A real value has its base among the real numbers above 1, and so is
    // above 1 itself, at a height above 0; no value has one at a height
    // whose real part is not above 0.
    for (target, height) in [
        ("-4", "2"),
        ("4", "-1"),
        ("4", "0"),
        ("4", "i"),
        ("2+i", "-1+i"),
        ("0.5", "2"),
        ("1", "2"),
    ] {
        let error = tetration::proot_complex_str("20", target, height).unwrap_err();
        assert!(
            error.starts_with("penta-root: takes a real value above 1 and a real height above 0"),
            "proot({target}, {height}): {error}"
        );
    }
}

#[test]
fn t2008_the_penta_root_gives_the_base_back() {
    // On both sides of e^(1/e), where the solver of the tetration changes,
    // at that base itself, between it and 1.6353, and above.
    for (base, height) in [
        ("2", "0.5"),
        ("e", "1.5"),
        ("1.3", "2.5"),
        ("eta", "0.5"),
        ("1.5", "0.5"),
        ("10", "0.25"),
    ] {
        let target = pen("45", base, height);
        let found = proot("20", &target.0, height);
        assert!(
            agree(&value(&found), &written(base), 19),
            "proot({base}^^^{height}, {height}) = {found:?}"
        );
    }
}

#[test]
fn t2009_the_modes_of_the_program() {
    let ok = |arguments: &[&str]| {
        let out = tet(arguments);
        assert!(out.status.success(), "{arguments:?}: {out:?}");
        printed(&out)
    };
    let pair = |re: &str, im: &str| (re.to_string(), im.to_string());
    // Two complex numbers or four real ones, the flags anywhere.
    let half = pair("1.63232474043606311847619515530", "0");
    assert_eq!(ok(&["-q", "--pen", "30", "e", "0.5"]), half);
    assert_eq!(ok(&["--pen", "30", "e", "0", "0.5", "0", "-q"]), half);
    assert_eq!(ok(&["30", "e", "--quiet", "0.5", "--pen"]), half);
    assert_eq!(
        ok(&["-q", "--pen", "20", "2", "3"]),
        pair("65536.000000000000000", "0")
    );
    assert_eq!(
        ok(&["-q", "--plog", "20", "2", "65536"]),
        pair("3.0000000000000000000", "0")
    );
    assert_eq!(
        ok(&["-q", "--plog", "20", "2", "0", "65536", "0"]),
        pair("3.0000000000000000000", "0")
    );
    assert_eq!(
        ok(&["-q", "--proot", "20", "7", "1"]),
        pair("7.0000000000000000000", "0")
    );
    assert_eq!(
        ok(&["-q", "--proot", "20", "7", "0", "1", "0"]),
        pair("7.0000000000000000000", "0")
    );
    // A base that is no real number above 1: complex values.
    assert_eq!(
        ok(&["-q", "--pen", "20", "0.5", "0.5"]),
        pair("6.3438903708653858964e-1", "1.2279159076161939832e-1")
    );
    assert_eq!(
        ok(&["-q", "--pen", "20", "1.2", "0.3", "0.25", "0.5"]),
        pair("1.0466255949603033026", "2.5059012501639389787e-1")
    );
    assert_eq!(
        ok(&["-q", "--plog", "20", "1.2+0.3i", "1.2+0.3i"]),
        pair("1.0000000000000000000", "0")
    );
    // Pentation and zeration in the numbers of every mode.
    assert_eq!(
        ok(&["-q", "20", "2^^^2", "zer(9, 1)"]),
        pair("256.00000000000000000", "0")
    );
    assert_eq!(
        ok(&["-q", "--slog", "20", "1∘1", "pen(2, 3)"]),
        pair("4.0000000000000000000", "0")
    );
    assert_eq!(
        ok(&["-q", "--pen", "20", "lzer(0, 0, 2)*2", "zlog(0, 4)"]),
        pair("65536.000000000000000", "0")
    );
    // A second mode is a usage error, like a wrong count of numbers.
    let usage = String::from_utf8(tet(&["--help"]).stdout).unwrap();
    for arguments in [
        vec!["--pen", "--plog", "20", "2", "3"],
        vec!["--pen", "--slog", "20", "2", "3"],
        vec!["--proot", "--sroot", "20", "2", "3"],
        vec!["--pen", "20", "2"],
        vec!["--plog", "20", "2", "0", "3"],
        vec!["--proot"],
    ] {
        let out = tet(&arguments);
        assert_eq!(out.status.code(), Some(2), "{arguments:?}");
        assert!(out.stdout.is_empty(), "{arguments:?}");
        assert_eq!(String::from_utf8_lossy(&out.stderr), usage, "{arguments:?}");
    }
    for needle in [
        "--pen ",
        "--plog ",
        "--proot ",
        "^^^ for pentation",
        "∘ for zeration",
        "b^^^(h+1) = b^^(b^^^h)",
    ] {
        assert!(usage.contains(needle), "--help lacks {needle:?}");
    }
    // An error is one line on stderr and the status 1.
    for (arguments, reason) in [
        (
            vec!["-q", "--pen", "20", "i", "0.5"],
            "error: pentation: the backward orbit of -1 under the super-logarithm reaches no \
             fixed point of b^^z",
        ),
        (
            vec!["-q", "--pen", "20", "towermin", "0.5"],
            "error: pentation: the tetration of the base 6.59880358453e-2 has no heights but \
             the whole ones",
        ),
        (
            vec!["-q", "--pen", "20", "2", "4"],
            "error: pentation: tetration 3 of 3 on the way",
        ),
        (
            vec!["-q", "--plog", "20", "1", "2"],
            "error: penta-logarithm: the bases 0 and 1 have the tower of the whole heights only",
        ),
        (
            vec!["-q", "--proot", "20", "-4", "2"],
            "error: penta-root: takes a real value above 1",
        ),
        (
            vec!["-q", "--pen", "20", "2", "1/0"],
            "error: invalid number \"1/0\": division by zero",
        ),
    ] {
        let out = tet(&arguments);
        assert_eq!(out.status.code(), Some(1), "{arguments:?}");
        assert!(out.stdout.is_empty(), "{arguments:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.starts_with(reason), "{arguments:?}: {stderr}");
        assert_eq!(stderr.lines().count(), 1, "{stderr}");
    }
    // The diagnostics of a pentation go to stderr, and can be switched off.
    let loud = tet(&["--pen", "12", "2", "0.5"]);
    assert!(loud.status.success());
    let stderr = String::from_utf8_lossy(&loud.stderr);
    assert!(stderr.contains("pen: base 2"), "{stderr}");
    assert!(
        stderr.contains("fixed point -1.743909176132737"),
        "{stderr}"
    );
    let quiet = tet(&["--pen", "12", "2", "0.5", "--silent"]);
    assert!(quiet.stderr.is_empty());
    assert_eq!(printed(&quiet), printed(&loud));
    let silent = Command::new(env!("CARGO_BIN_EXE_tet"))
        .args(["--pen", "12", "2", "0.5"])
        .env("SILENT", "1")
        .output()
        .unwrap();
    assert!(silent.stderr.is_empty());
    assert_eq!(printed(&silent), printed(&loud));
}

#[test]
fn t2010_what_pentation_does_not_take() {
    let prec = cnum::digits_to_bits(20);
    let number = |re: i32, im: i32| Complex::with_val_64(prec, (re, im));
    let nan = Complex::with_val_64(
        prec,
        (Float::with_val_64(prec, rug::float::Special::Nan), 0),
    );
    let infinite = Complex::with_val_64(
        prec,
        (Float::with_val_64(prec, rug::float::Special::Infinity), 0),
    );
    type Solver = fn(&Complex, &Complex, u64, u64) -> Result<Complex, String>;
    let solvers: [(&str, Solver); 3] = [
        ("pentate", pentation::pentate),
        ("plog", pentation::plog),
        ("proot", pentation::proot),
    ];
    for (name, solver) in solvers {
        for (a, b) in [(&nan, &number(2, 0)), (&number(2, 0), &infinite)] {
            let error = solver(a, b, prec, 20).unwrap_err();
            assert_eq!(error, "pentation takes finite numbers", "{name}");
        }
        // The precision must hold the digits.
        assert!(
            solver(&number(2, 0), &number(3, 0), 8, 20).is_err(),
            "{name}"
        );
    }
    // Heights that are no whole numbers from -2 on: the bases 0 and 1 have
    // none, a neutral base has no tetration to iterate, and the backward
    // orbit of -1 has to reach a fixed point (for the base i the
    // super-logarithm does not make its first step).
    let half = Complex::with_val_64(prec, (cnum::parse_float("0.5", prec).unwrap(), 0));
    let neutral = tetration::expression::complex("e^(-e)", prec).unwrap();
    let tower_only = "the bases 0 and 1 have the tower of the whole heights only";
    for (base, reason) in [
        (number(1, 0), tower_only),
        (number(0, 0), tower_only),
        (neutral.clone(), "has no heights but the whole ones"),
        (number(0, 1), "reaches no fixed point of b^^z"),
    ] {
        for height in [half.clone(), number(-3, 0), number(2, 1)] {
            let error = pentation::pentate(&base, &height, prec, 20).unwrap_err();
            assert!(error.starts_with("pentation: "), "{base}: {error}");
            assert!(error.contains(reason), "{base}: {error}");
        }
    }
    for (base, reason) in [
        (number(1, 0), tower_only),
        (number(0, 0), tower_only),
        (neutral, "has no heights but the whole ones"),
    ] {
        let error = pentation::plog(&base, &half, prec, 20).unwrap_err();
        assert!(error.contains(reason), "{base}: {error}");
    }
    // The penta-root: a real value above 1 at a real height above 0, or a
    // value of a size above 1 at a height with a real part above 0.
    let small = Complex::with_val_64(prec, (half.real(), half.real()));
    for (value, height) in [
        (number(-4, 0), number(2, 0)),
        (half.clone(), number(2, 0)),
        (number(2, 0), number(-1, 0)),
        (number(2, 0), number(0, 0)),
        (small, number(2, 0)),
        (number(2, 1), number(-1, 1)),
        (number(2, 1), number(0, 1)),
    ] {
        let error = pentation::proot(&value, &height, prec, 20).unwrap_err();
        assert!(
            error.starts_with("penta-root: takes a real value above 1 and a real height above 0"),
            "{value} {height}: {error}"
        );
    }
    // A real base above 1 has them all: below -2 the pentation goes on to
    // its limit, the fixed point of b^^x.
    let low = pentation::pentate(&number(2, 0), &number(-3, 0), prec, 20).unwrap();
    assert!(low.imag().is_zero() && *low.real() < -1.5 && *low.real() > -1.75);
}

#[test]
fn t2013_bases_that_are_no_real_numbers_above_one() {
    // The regular iteration of b^^z at the fixed point that the backward
    // orbit of -1 reaches, against the independent references. A real base
    // below 1 has complex values at real heights: its tetration has them.
    for (base, height, re, im) in [
        (
            "0.5",
            "0.5",
            "0.63438903708653858964",
            "0.12279159076161939832",
        ),
        (
            "0.5",
            "0.25+0.5i",
            "0.60280675042953756676",
            "0.11164835367338285345",
        ),
        (
            "0.5",
            "-1.5",
            "0.64109393090096093566",
            "-0.00091430848161114692678",
        ),
        (
            "0.3",
            "0.5",
            "0.54897564519203296243",
            "0.12721330181899653041",
        ),
        (
            "0.3",
            "0.25+0.5i",
            "0.51847017149981899473",
            "0.15538509481284532422",
        ),
        (
            "0.9",
            "0.5",
            "0.89834711410088593727",
            "0.0035103047296216347604",
        ),
        (
            "0.9",
            "-1.5",
            "0.90409632498346478702",
            "0.000035911119788478107501",
        ),
        (
            "1.2+0.3i",
            "0.5",
            "1.195566185436046496",
            "0.17341837374103041787",
        ),
        (
            "1.2+0.3i",
            "0.25+0.5i",
            "1.0466255949603033026",
            "0.25059012501639389787",
        ),
        (
            "1.2+0.3i",
            "-1.5",
            "-0.57275115444756402136",
            "0.041176118407019358535",
        ),
        (
            "1+i",
            "0.5",
            "1.3681485570570836686",
            "0.47078571076559038998",
        ),
        (
            "1+i",
            "-1.5",
            "-0.52404588342735231917",
            "0.070470503014807365415",
        ),
        (
            "0.7+0.7i",
            "0.5",
            "1.1898257096310523682",
            "0.53721423744450458459",
        ),
    ] {
        let found = pen("20", base, height);
        assert!(
            agree(&value(&found), &number(re, im), 18),
            "{base}^^^({height}) = {found:?}"
        );
    }
    // The base below the real axis is the mirror image.
    let above = pen("20", "1.2+0.3i", "0.25+0.5i");
    let below = pen("20", "1.2-0.3i", "0.25-0.5i");
    assert_eq!(below.0, above.0);
    assert_eq!(below.1, format!("-{}", above.1));
    // The whole heights are the tower, as for every base.
    for (base, height, expected) in [
        ("0.5", "-2", "-1"),
        ("1.2+0.3i", "0", "1"),
        ("1.2+0.3i", "1", "1.2+0.3i"),
        ("1.2+0.3i", "2", "(1.2+0.3i)^^(1.2+0.3i)"),
        ("0.5", "3", "0.5^^(0.5^^0.5)"),
    ] {
        let found = pen("20", base, height);
        assert!(
            agree(&value(&found), &written(expected), 19),
            "{base}^^^{height} = {found:?}"
        );
    }
    assert_eq!(pen("20", "0.5", "-1"), ("0".to_string(), "0".to_string()));
}

#[test]
fn t2014_the_equations_of_a_complex_base() {
    // b^^^(h + 1) = b^^(b^^^h), with the tetration of this crate.
    let base = "1.2+0.3i";
    for height in ["0.5", "0.25+0.5i", "-1.5"] {
        let lower = pen("25", base, height);
        let upper = pen("25", base, &format!("({height}) + 1"));
        let step = tetration::tetrate_complex_str("25", base, &joined(&lower)).unwrap();
        assert!(
            agree(&value(&upper), &value(&step), 22),
            "{base}^^^({height} + 1) = {upper:?}, its tetration step {step:?}"
        );
        // The penta-logarithm finds the height again.
        let back = plog("20", base, &joined(&lower));
        assert!(
            agree(&value(&back), &written(height), 17),
            "plog({base}, {base}^^^({height})) = {back:?}"
        );
    }
    // The values of the tower have their heights at once.
    assert_eq!(plog("20", base, base).0, "1.0000000000000000000");
    assert_eq!(plog("20", "0.5", "1"), ("0".to_string(), "0".to_string()));
    assert_eq!(plog("20", "0.5", "0").0, "-1.0000000000000000000");
    // The tetration of a base inside the Shell-Thron region is periodic, and
    // so a pentation is the value of more than one height that are no
    // period of the pentation apart: the penta-logarithm gives the one that
    // its backward orbit reaches, here another one than 0.5, whose
    // pentation is the same value.
    let value_of_half = pen("20", "0.5", "0.5");
    let other = plog("20", "0.5", &joined(&value_of_half));
    assert!(
        agree(
            &value(&other),
            &number("0.74409285098294181418", "-0.071622291784586517742"),
            17
        ),
        "{other:?}"
    );
    let again = pen("20", "0.5", &joined(&other));
    assert!(
        agree(&value(&again), &value(&value_of_half), 17),
        "{again:?}"
    );
    // The pentation of the complex bases continues that of the real ones:
    // a step of the base along the imaginary axis changes the value by i
    // times what the same step along the real axis does (the real bases are
    // computed by other code, at their real fixed point).
    let at = |base: &str| value(&pen("25", base, "0.5"));
    let prec = wide();
    let here = at("1.3");
    let along = Complex::with_val_64(prec, &at("1.3 + 1e-7") - &here);
    let across = Complex::with_val_64(prec, &at("1.3 + 1e-7*i") - &here);
    let turned = Complex::with_val_64(prec, &along * Complex::with_val_64(prec, (0, 1)));
    let gap = cnum::abs(&Complex::with_val_64(prec, &across - &turned), prec);
    assert!(
        gap <= cnum::abs(&along, prec) * cnum::epsilon(5, prec),
        "along {along}, across {across}"
    );
}

#[test]
fn t2015_the_penta_root_of_complex_values() {
    // A tower: the base b with b^^b = z, for a complex z.
    let target = pen("25", "1.5+0.5i", "2");
    let root = proot("20", &joined(&target), "2");
    assert!(agree(&value(&root), &written("1.5+0.5i"), 18), "{root:?}");
    // The value below the real axis has the mirror image.
    let mirrored = (target.0.clone(), format!("-{}", target.1));
    let below = proot("20", &joined(&mirrored), "2");
    assert_eq!(below.0, root.0);
    assert_eq!(below.1, format!("-{}", root.1));
    // A height that is no whole number: every step of the search is the
    // pentation of a complex base.
    let target = pen("20", "1.2+0.3i", "0.5");
    let root = proot("12", &joined(&target), "0.5");
    assert!(agree(&value(&root), &written("1.2+0.3i"), 10), "{root:?}");
    // With the height 1 the base is the value itself, whatever it is.
    assert_eq!(
        proot("20", "-3+4i", "1"),
        (
            "-3.0000000000000000000".to_string(),
            "4.0000000000000000000".to_string()
        )
    );
}

/// The bases outside the Shell-Thron region, whose tetration is the
/// two-sided theta mapping: a pentation of one takes one to five minutes.
#[test]
#[ignore = "about fifteen minutes: pentations of complex bases outside the Shell-Thron region"]
fn t2016_bases_outside_the_shell_thron_region() {
    for (base, height, re, im) in [
        (
            "2+3i",
            "0.5",
            "1.8131742235933397117",
            "0.42562155805113219578",
        ),
        (
            "3+2i",
            "0.25+0.5i",
            "1.022324932318367729",
            "0.61814479547962830312",
        ),
    ] {
        let found = pen("20", base, height);
        assert!(
            agree(&value(&found), &number(re, im), 18),
            "{base}^^^({height}) = {found:?}"
        );
    }
    // The pentation has the period 2 pi i / ln(lambda) in the height, which
    // for these bases is not on the imaginary axis: of the heights of a
    // value the penta-logarithm gives the one beside the real axis.
    let back = plog(
        "20",
        "2+3i",
        "1.8131742235933397117 + 0.42562155805113219578*i",
    );
    assert!(agree(&value(&back), &written("0.5"), 16), "{back:?}");
    // Next to the real bases above e^(1/e) the pentation continues theirs.
    let at = |base: &str| value(&pen("20", base, "0.5"));
    let prec = wide();
    let here = at("3");
    let along = Complex::with_val_64(prec, &at("3 + 1e-4") - &here);
    let across = Complex::with_val_64(prec, &at("3 + 1e-4*i") - &here);
    let turned = Complex::with_val_64(prec, &along * Complex::with_val_64(prec, (0, 1)));
    let gap = cnum::abs(&Complex::with_val_64(prec, &across - &turned), prec);
    assert!(
        gap <= cnum::abs(&along, prec) * cnum::epsilon(3, prec),
        "along {along}, across {across}"
    );
    // A penta-root whose search leaves the real bases above e^(1/e).
    let root = proot("20", "2+3i", "3");
    assert!(
        agree(
            &value(&root),
            &number("1.8800251015866704287", "0.12692381954344521497"),
            17
        ),
        "{root:?}"
    );
    let image = pen("18", &joined(&root), "3");
    assert!(agree(&value(&image), &written("2+3i"), 16), "{image:?}");
}

#[test]
fn t2011_zeration() {
    // The zeration of the sequence is the successor of its second operand,
    // and its inverse the predecessor; the logarithmic one is another
    // operation, of three operands.
    let whole = |text: &str| {
        let found = tetration::tetrate_complex_str("20", text, "1")
            .unwrap_or_else(|error| panic!("{text}: {error}"));
        assert_eq!(found.1, "0", "{text}");
        found.0
    };
    for (text, expected) in [
        ("5∘7", "8.0000000000000000000"),
        ("zer(5, 7)", "8.0000000000000000000"),
        ("hyp0(i, 7)", "8.0000000000000000000"),
        ("zlog(5, 8)", "7.0000000000000000000"),
        ("zlog(5, 5∘7)", "7.0000000000000000000"),
        ("2 + 3∘4 * 5", "21.000000000000000000"),
        ("lzer(5, 5, 2)", "6.0000000000000000000"),
        ("lzinv(6, 5, 2)", "5.0000000000000000000"),
        ("lzer(2, 3, e)", "3.3132616875182228340"),
        ("lzer(3, 5, 100)", "5.0000217136384313348"),
    ] {
        assert_eq!(whole(text), expected, "{text}");
    }
    // The recurrence that makes it the rank 0: a + (b + 1) = a∘(a + b), as
    // a * (b + 1) = a + a * b one rank higher.
    assert_eq!(whole("3 + (4 + 1)"), whole("3∘(3 + 4)"));
    let complex = tetration::tetrate_complex_str("20", "zer(2+3i, 4-5i)", "1").unwrap();
    assert_eq!(
        complex,
        (
            "5.0000000000000000000".to_string(),
            "-5.0000000000000000000".to_string()
        )
    );
    // Four real numbers: an operand may be complex inside, the result not.
    let parts = tetration::tetrate_str("20", "re(zer(i, 1+i))", "im(zer(i, 1+i))", "1", "0");
    assert_eq!(
        parts.unwrap(),
        (
            "2.0000000000000000000".to_string(),
            "1.0000000000000000000".to_string()
        )
    );
}

#[test]
fn t2012_the_modes_of_logarithmic_zeration() {
    let pair = |re: &str, im: &str| (re.to_string(), im.to_string());
    // Three complex numbers, or their six parts: mpmath references.
    for (found, re, im) in [
        (
            tetration::lzer_complex_str("30", "2", "3", "e"),
            "3.31326168751822283404899549497",
            "0",
        ),
        (
            tetration::lzinv_complex_str("30", "3", "2", "e"),
            "2.54132485461291810897835635493",
            "0",
        ),
        (
            tetration::lzer_complex_str("30", "1+2i", "3-i", "2+i"),
            "3.03154663473308239534999443686",
            "-9.56854210951180632955608045253e-1",
        ),
        (
            tetration::lzer_str("30", ["1", "2", "3", "-1", "2", "1"]),
            "3.03154663473308239534999443686",
            "-9.56854210951180632955608045253e-1",
        ),
        (
            tetration::lzinv_complex_str("30", "3-i", "1+2i", "2+i"),
            "2.97050709436067755264486485648",
            "-1.04484208077581707107428357246",
        ),
        (
            tetration::lzinv_str("30", ["3", "-1", "1", "2", "2", "1"]),
            "2.97050709436067755264486485648",
            "-1.04484208077581707107428357246",
        ),
        (
            tetration::lzer_complex_str("30", "0.3", "-1.7", "0.25"),
            "-1.74373142062516970412703300541",
            "0",
        ),
        (
            tetration::lzinv_complex_str("30", "pi", "e", "10"),
            "2.93587008349980681956366832058",
            "0",
        ),
        // A larger power taken away: the logarithm of a negative number.
        (
            tetration::lzinv_complex_str("20", "3", "4", "2"),
            "3.0000000000000000000",
            "4.5323601418271938096",
        ),
        // The base 2 makes x + 1 of x and x, sqrt(2) x + 2, 1/2 x - 1.
        (
            tetration::lzer_complex_str("20", "3", "3", "2"),
            "4.0000000000000000000",
            "0",
        ),
        (
            tetration::lzer_complex_str("20", "3", "3", "sqrt(2)"),
            "5.0000000000000000000",
            "0",
        ),
        (
            tetration::lzer_complex_str("20", "3", "3", "1/2"),
            "2.0000000000000000000",
            "0",
        ),
        (
            tetration::lzinv_complex_str("20", "4", "3", "2"),
            "3.0000000000000000000",
            "0",
        ),
        // The inverse gives the operand back.
        (
            tetration::lzinv_complex_str("25", "lzer(2+i, 3-2i, 1.5+i)", "3-2i", "1.5+i"),
            "2.000000000000000000000000",
            "1.000000000000000000000000",
        ),
    ] {
        assert_eq!(found.unwrap(), pair(re, im));
    }
    // The mode and the function of the expressions are one computation.
    assert_eq!(
        tetration::lzer_complex_str("40", "2", "pi", "e+i").unwrap(),
        tetration::tetrate_complex_str("40", "lzer(2, pi, e+i)", "1").unwrap()
    );
    for (found, reason) in [
        (
            tetration::lzer_complex_str("20", "1", "2", "1"),
            "lzer: takes a base other than 0 and 1",
        ),
        (
            tetration::lzinv_complex_str("20", "1", "2", "0"),
            "lzinv: takes a base other than 0 and 1",
        ),
        (
            tetration::lzinv_complex_str("20", "3", "3", "2"),
            "lzinv: b^x = b^y",
        ),
        (
            tetration::lzer_complex_str("20", "0", "i*pi", "e"),
            "the value cancels below every precision tried",
        ),
        (
            tetration::lzer_complex_str("0", "1", "2", "3"),
            "precision must be positive",
        ),
        (
            tetration::lzer_complex_str("x", "1", "2", "3"),
            "invalid precision",
        ),
        (
            tetration::lzer_complex_str("20", "1", "y", "3"),
            "invalid number \"y\": unknown name y",
        ),
        (
            tetration::lzer_complex_str("20", "1", "2", "3+"),
            "invalid number \"3+\": the expression ends early",
        ),
        (
            tetration::lzer_str("20", ["1+i", "0", "2", "0", "3", "0"]),
            "invalid number \"1+i\": it is not real",
        ),
    ] {
        let error = found.unwrap_err();
        assert!(error.starts_with(reason), "{error}");
    }

    // The program: the flags anywhere, three numbers or six.
    let ok = |arguments: &[&str]| {
        let out = tet(arguments);
        assert!(out.status.success(), "{arguments:?}: {out:?}");
        printed(&out)
    };
    let sum = pair("3.31326168751822283404899549497", "0");
    assert_eq!(ok(&["-q", "--lzer", "30", "2", "3", "e"]), sum);
    assert_eq!(ok(&["30", "2", "--lzer", "3", "e", "--quiet"]), sum);
    assert_eq!(ok(&["--lzer", "30", "2", "0", "3", "0", "e", "0"]), sum);
    assert_eq!(
        ok(&["-q", "--lzinv", "20", "4", "0", "3", "0", "2", "0"]),
        pair("3.0000000000000000000", "0")
    );
    let usage = String::from_utf8(tet(&["--help"]).stdout).unwrap();
    for arguments in [
        vec!["--lzer", "20", "1", "2"],
        vec!["--lzer", "20", "1", "2", "3", "4"],
        vec!["--lzer", "--lzinv", "20", "1", "2", "3"],
        vec!["--lzer", "--pen", "20", "1", "2", "3"],
        vec!["--lzinv", "--slog", "20", "1", "2"],
        vec!["--lzer"],
    ] {
        let out = tet(&arguments);
        assert_eq!(out.status.code(), Some(2), "{arguments:?}");
        assert!(out.stdout.is_empty(), "{arguments:?}");
        assert_eq!(String::from_utf8_lossy(&out.stderr), usage, "{arguments:?}");
    }
    for needle in [
        "--lzer|--lzinv <precision_digits> <x> <y> <base>",
        "prints log_b(b^x + b^y)",
        "prints log_b(b^x - b^y)",
        "NOT of the family",
    ] {
        assert!(usage.contains(needle), "--help lacks {needle:?}");
    }
    let refused = tet(&["-q", "--lzer", "20", "1", "2", "1"]);
    assert_eq!(refused.status.code(), Some(1));
    assert!(refused.stdout.is_empty());
    assert_eq!(
        String::from_utf8_lossy(&refused.stderr),
        "error: lzer: takes a base other than 0 and 1\n"
    );
}
