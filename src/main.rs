use std::env;
use std::process::ExitCode;

const USAGE: &str = "\
Usage: tet [--quiet|--silent|-q] <precision_digits> <base_re> <base_im> <height_re> <height_im>
       tet [-q] --slog|--ate   <precision_digits> <base_re> <base_im> <value_re> <value_im>
       tet [-q] --sroot|--ssrt <precision_digits> <value_re> <value_im> <height_re> <height_im>
       tet [-q] --pen          <precision_digits> <base_re> <base_im> <height_re> <height_im>
       tet [-q] --plog         <precision_digits> <base_re> <base_im> <value_re> <value_im>
       tet [-q] --proot        <precision_digits> <value_re> <value_im> <height_re> <height_im>
       tet [-q] <precision_digits> <base> <height>
       tet [-q] --slog|--ate   <precision_digits> <base> <value>
       tet [-q] --sroot|--ssrt <precision_digits> <value> <height>
       tet [-q] --pen          <precision_digits> <base> <height>
       tet [-q] --plog         <precision_digits> <base> <value>
       tet [-q] --proot        <precision_digits> <value> <height>
       tet [-q] --lzer|--lzinv <precision_digits> <x> <y> <base>
       tet [-q] --lzer|--lzinv <precision_digits> <x_re> <x_im> <y_re> <y_im> <base_re> <base_im>

  Computes complex tetration F_b(h), where F_b(0) = 1 and F_b(z+1) = b^F_b(z).
  The three modes concern one equation, b^^h = value (that is, F_b(h) = value):
  give two of base, height and value, and the third is printed. Each of the
  two is written as two real numbers, its real part then its imaginary part,
  or as one complex number: tet 30 1.5 0.5 1 0.7 is tet 30 1.5+0.5i 1+0.7i.
  Three more modes do the same for pentation, b^^^h = value.

    mode               arguments (after digits)   prints                    like
    no flag            base b, height h           value b^^h                b^h
    --slog  | --ate    base b, value              height h: b^^h = value    log_b(value)
    --sroot | --ssrt   value, height h            base b: b^^h = value      value^(1/h)
    --pen              base b, height h           value b^^^h               b^^h
    --plog             base b, value              height h: b^^^h = value   --slog
    --proot            value, height h            base b: b^^^h = value     --sroot

  --slog  (alias --ate, arc-tetration): super-logarithm.
  --sroot (alias --ssrt): super-root; the value comes first, the height second.
  Both verify their answer by computing b^^h again, and fail when there is no
  solution they can find and verify. The flags may stand anywhere on the
  command line.

  --pen: pentation, the operation after tetration: b^^^0 = 1 and
  b^^^(h+1) = b^^(b^^^h), so b^^^1 = b, b^^^2 = b^^b, b^^^3 = b^^(b^^b).
  A whole height from -2 on is that tower, for every base. At any other
  height, real or complex, the pentation is the one that is analytic at its
  limit for h -> -infinity, a fixed point of z -> b^^z (regular iteration):
  for a real base above 1 the real one between -2 and -1, for another base
  the one that the tower -1, slog(-1), slog(slog(-1)), ... runs into, where
  it runs into one.
  --plog (penta-logarithm) and --proot (penta-root) are its two inverses, and
  verify their answer by computing b^^^h again.

  Zeration, the operation before addition, needs no mode: it is the function
  zer of the expressions below, a∘b = b + 1 (see the functions).

  --lzer and --lzinv: logarithmic zeration, an operation of three numbers
  that is NOT of the family of addition, multiplication, powers, tetration
  and pentation (whose zeration is the b + 1 above, with the inverse c - 1):
    --lzer   x, y, base b   prints log_b(b^x + b^y)
    --lzinv  x, y, base b   prints log_b(b^x - b^y), the w with lzer(w, y, b) = x
  Addition distributes over it as multiplication does over addition. The
  three numbers may be complex, the base too (principal logarithms); the
  bases 0 and 1 are refused. With the base 2 the --lzer of x and x is x + 1,
  with the base e it is x + ln 2.

What the modes take (b base, h height, z value; each a complex number):
  b^^h     b: every number but the neutral bases other than e^(1/e): e^-e
           and the others on the edge of the Shell-Thron region, where the
           fixed point of b^z neither attracts nor repels. 0 has the whole
           heights from 0 on only; 1^^h is 1.
           h: every number but -2, -3, ... (for a base inside that region
           also those plus a period of its tetration). A tower that leaves
           the range of the numbers is an error.
  --slog   b: as for b^^h, without 0 and 1.
           z: every value that the tetration of b takes. Its limits are
           none (a fixed point of b^z), nor is what lies beyond them for a
           base between 1 and e^(1/e) (4 for the base sqrt(2)).
           Of the heights of z the principal one is printed: slog(1) = 0.
  --sroot  z: every number; 0 at the heights 1, 3, 5, ... only.
           h: every number but 0, -1, -2, ...
           At the whole heights 2 to 100 the root is the principal one.
           Elsewhere it is the one that a path from the real root reaches,
           and an error where the path reaches none.
  b^^^h    b: at a whole height from -2 on, every base of b^^h (0 and 1:
           from 0 on). At another height: every real number above 1, and
           the other bases whose tower -1, slog(-1), ... runs into a fixed
           point of b^^z. Those are the complex bases outside the
           Shell-Thron region (half a minute to minutes each), the negative
           bases but -1, the real bases from about 0.15 to 1, and the bases
           inside that region next to the real axis (1+i, 0.9+0.5i).
           Not 0, 1, -1, the neutral bases, the real bases below about 0.15,
           and the bases inside the region away from the real axis (i,
           0.5+0.5i): they have the whole heights only.
           h: every number. The values end where a tetration on the way
           ends: beyond the range of the numbers, or at a singular height.
  --plog   b: as for b^^^h at a height that is no whole number.
           z: every value whose way back under the super-logarithm runs
           into the fixed point; 1, 0, -1 and b have their heights 0, -1,
           -2 and 1 at once. Of the heights that differ by periods of the
           pentation, the one beside the real axis is printed.
  --proot  h = 1: every z; the base is z.
           A real z above 1 at a real h above 0: the real base above 1.
           Otherwise |z| above 1 and Re h above 0, one of them not real: a
           complex base, searched from that real one, each step a pentation
           (seconds to minutes in all; an hour where the base lies far from
           the real ones), and an error where the search ends without one.
  --lzer, --lzinv   x, y: every number. b: every number but 0 and 1.
           --lzinv of two equal operands is the logarithm of 0: an error.
  Every inverse is the answer of one branch, checked by the forward
  function. README sections 3.1, 3.4 and 8 say more.

Arguments:
  precision_digits     positive integer; number of decimal digits of precision
  base_re, base_im     the base b = base_re + i base_im
  height_re, height_im the height h = height_re + i height_im
  value_re, value_im   the tetration value to invert, value_re + i value_im
  base, height, value  the same three numbers, each as one complex argument

  Each of these is a decimal number or a constant expression (quote it
  for the shell), computed to the precision of the run:

    numbers      12, -0.5, 1e-30, and i (or j) for the imaginary unit
    constants    the names listed below: pi, e, eta, ...
    operators    + - * / ^ (or **), ^^ for tetration, ^^^ for pentation,
                 ∘ for zeration, and brackets
    products     need no sign: 2pi, 3i, 2(1+i)
    functions    the names listed below: sqrt(2), ln(3), tet(b, h), ...

  A leading sign binds less than ^, and ^ less than ^^; both group from the
  right: -2^2 = -4, 2^3^2 = 2^9, 2^^3^2 = (2^^3)^2. There are no variables.
  ^^^ binds more than ^^ and groups from the right as well: 2^^2^^^2 is
  2^^(2^^^2). The sign of zeration binds less than + and groups from the
  left: 1∘2+3 = 1∘(2+3), 1∘2∘3 = (1∘2)∘3.
  With four numbers each of them must be real, a complex one is an error:
  re(z) is the real part of anything. With two numbers each is complex, so
  2 1 0.5 0 and 2+i 0.5 are the same base and height.

  The expression is evaluated twice, with every operation rounded down and
  with every operation rounded up, until both agree beyond the precision of
  the run; digits lost to cancellation are added. A value that cancels to
  nothing at every precision tried is refused, like sin(pi): write 0. A
  tetration inside an argument is computed by tet itself, to more digits
  than the run's.

Constants (names, meaning):
{constants}

Functions (z, w complex; x, y real; names with the same meaning share a line):
{functions}

Output (on stdout):
  Two lines: real part on line 1, imaginary part on line 2, of the value
  (of the height with --slog and --plog, of the base with --sroot and
  --proot).

Diagnostics:
  Algorithm choice and per-iteration diagnostics print to stderr by
  default. Use --quiet, --silent or -q, or set SILENT=1 (also
  t/true/y/yes/on), to suppress progress diagnostics. Fatal errors
  still print to stderr and exit with nonzero status.

Examples:
  tet 50 2 0 3 0          # 2^^3 = 16, 50 digits
  tet 50 2 3              # the same, each number as one argument
  tet 100 e 0 0.5 0       # base e to 100 digits
  tet 30 1.5 0.5 1 0.7    # complex base, complex height
  tet 30 1.5+0.5i 1+0.7i  # the same
  tet 30 'pi*e^e-pow(2, 0.5)' 0 '1/3' 0
  tet 30 '2^^2' 're(ate(2+i, 1.5-0.5i))' 'pi/e' 'ssrt(16, 3)/4'
  tet 30 '2^^2 + i*ate(2+i, 1.5-0.5i)' 'pi/e + i*ssrt(16, 3)/4'
  tet --slog 30 2 0 16 0  # the height h with 2^^h = 16, i.e. 3
  tet --slog 30 2 16      # the same
  tet --sroot 30 16 0 3 0 # the base b with b^^3 = 16, i.e. 2
  tet --sroot 30 16 3     # the same
  tet --pen 30 2 3        # 2^^^3 = 2^^(2^^2) = 65536
  tet --pen 30 e 0.5      # e^^^0.5 = 1.63232474043606311847619515530
  tet --plog 30 2 65536   # the height h with 2^^^h = 65536, i.e. 3
  tet --proot 30 65536 3  # the base b with b^^^3 = 65536, i.e. 2
  tet 30 '2^^^0.5' '1∘1'  # (2^^^0.5)^^2: pentation and zeration as operators
  tet --lzer 30 2 3 e     # ln(e^2 + e^3) = 3.31326168751822283404899549497
  tet --lzer 30 3 3 2     # log_2(2^3 + 2^3) = 4: base 2 gives the successor
  tet --lzinv 30 4 3 2    # log_2(2^4 - 2^3) = 3
";

/// A function of two complex numbers, and the same with each number as its
/// real and its imaginary part.
type Complex = fn(&str, &str, &str) -> Result<(String, String), String>;
type Parts = fn(&str, &str, &str, &str, &str) -> Result<(String, String), String>;
/// A function of three complex numbers, and the same with their six parts.
type Three = fn(&str, &str, &str, &str) -> Result<(String, String), String>;
type ThreeParts = fn(&str, [&str; 6]) -> Result<(String, String), String>;

fn usage() -> String {
    USAGE
        .replace("{constants}\n", &tetration::constants::help())
        .replace("{functions}\n", &tetration::expression::help())
}

fn main() -> ExitCode {
    let mut args: Vec<String> = env::args().collect();
    let quiet = args
        .iter()
        .skip(1)
        .any(|arg| matches!(arg.as_str(), "--quiet" | "--silent" | "-q"));
    args.retain(|arg| !matches!(arg.as_str(), "--quiet" | "--silent" | "-q"));
    tetration::cnum::set_quiet(quiet);
    // The functions other than tetration, each with its flags.
    let modes: [(&[&str], Complex, Parts); 5] = [
        (
            &["--slog", "--ate"],
            tetration::slog_complex_str,
            tetration::slog_str,
        ),
        (
            &["--sroot", "--ssrt"],
            tetration::sroot_complex_str,
            tetration::sroot_str,
        ),
        (
            &["--pen"],
            tetration::pentate_complex_str,
            tetration::pentate_str,
        ),
        (
            &["--plog"],
            tetration::plog_complex_str,
            tetration::plog_str,
        ),
        (
            &["--proot"],
            tetration::proot_complex_str,
            tetration::proot_str,
        ),
    ];
    // The functions of three numbers.
    let triples: [(&str, Three, ThreeParts); 2] = [
        ("--lzer", tetration::lzer_complex_str, tetration::lzer_str),
        (
            "--lzinv",
            tetration::lzinv_complex_str,
            tetration::lzinv_str,
        ),
    ];
    let flagged = |flags: &[&str]| args.iter().skip(1).any(|arg| flags.contains(&arg.as_str()));
    let chosen: Vec<(Complex, Parts)> = modes
        .iter()
        .filter(|(flags, ..)| flagged(flags))
        .map(|(_, complex, parts)| (*complex, *parts))
        .collect();
    let triple: Vec<(Three, ThreeParts)> = triples
        .iter()
        .filter(|(flag, ..)| flagged(&[flag]))
        .map(|(_, complex, parts)| (*complex, *parts))
        .collect();
    args.retain(|arg| {
        !modes
            .iter()
            .any(|(flags, ..)| flags.contains(&arg.as_str()))
            && !triples.iter().any(|(flag, ..)| flag == arg)
    });

    if args.len() == 2 && (args[1] == "--help" || args[1] == "-h") {
        print!("{}", usage());
        return ExitCode::SUCCESS;
    }
    // One mode at most: two of them are a usage error.
    let mode: Option<(Complex, Parts)> = match (&chosen[..], &triple[..]) {
        ([], []) => Some((tetration::tetrate_complex_str, tetration::tetrate_str)),
        ([mode], []) => Some(*mode),
        _ => None,
    };
    let result = match (mode, &triple[..], &args[1..]) {
        (Some((complex, _)), _, [digits, first, second]) => Some(complex(digits, first, second)),
        (Some((_, parts)), _, [digits, first_re, first_im, second_re, second_im]) => {
            Some(parts(digits, first_re, first_im, second_re, second_im))
        }
        (None, [(complex, _)], [digits, x, y, base]) if chosen.is_empty() => {
            Some(complex(digits, x, y, base))
        }
        (None, [(_, parts)], [digits, x_re, x_im, y_re, y_im, base_re, base_im])
            if chosen.is_empty() =>
        {
            Some(parts(digits, [x_re, x_im, y_re, y_im, base_re, base_im]))
        }
        _ => None,
    };
    let Some(result) = result else {
        eprint!("{}", usage());
        return ExitCode::from(2);
    };
    match result {
        Ok((re, im)) => {
            println!("{}", re);
            println!("{}", im);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {}", e);
            ExitCode::from(1)
        }
    }
}
