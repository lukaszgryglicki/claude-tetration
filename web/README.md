# The web page and HTTP API of `tet`

`tet-web` is a small server that puts a page and an HTTP API in front of the
`tet` binary. A request names a function, a precision and two numbers
(three for a logarithmic zeration); the
server runs `tet` with them and returns what it printed. The numerical crate
is not linked and not changed: every computation is one `tet` process.

The same page and the same server have a second program next to `tet`:
[symbolic-math](https://github.com/lukaszgryglicki/symbolic-math), a computer
algebra system that uses `tet` for its tetrations. Its part of the page and
its API are at `/sm` ([symbolic-math](#symbolic-math)).

A public instance runs at <https://hyp4.duckdns.org/>, over IPv4 and IPv6.
It speaks HTTPS only: `http://hyp4.duckdns.org` and the bare address of the
machine answer with nothing but a redirect to `https://hyp4.duckdns.org`.

```
web/
  server/     the server: Rust, standard library only (crate tet-web)
  static/     the page: index.html (a template), app.js, style.css; all of
              them are built into the binary
  freebsd/    rc.d service, settings file, Caddy configurations, install.sh
  deploy.sh   copy the tree to a FreeBSD machine, build and install there
  ctl.sh      start, stop, status, log and time limit of the installed
              service, and who asks it for what (installed as tet-webctl)
```

The parts of this file: [Examples](#examples), [The page](#the-page),
[The API](#the-api), [symbolic-math](#symbolic-math),
[Calculations that take longer](#calculations-that-take-longer),
[No calculation outlives its limit](#no-calculation-outlives-its-limit),
[The cache](#the-cache), [The counter](#the-counter), [Settings](#settings),
[The log](#the-log), [The journal and its views](#the-journal-and-its-views),
[Running it](#running-it), [Installing on FreeBSD](#installing-on-freebsd),
[Administration](#administration).

## Examples

The reply is JSON, or the two lines of `tet` with `format=text`:

```console
$ curl 'https://hyp4.duckdns.org/?prec=20&func=ate&base=2&value=65536'
{"func":"ate","prec":20,"base":"2","value":"65536","result":"height","re":"4.0000000000000000000","im":"0","seconds":1.843,"cached":false,"command":"tet --ate 20 2 65536"}
$ curl 'https://hyp4.duckdns.org/?func=tet&base=2&height=0.5&format=text'
1.4587818160364217007
0
$ curl 'https://hyp4.duckdns.org/?prec=30&func=ssrt&value=16&height=3&format=text'
2.00000000000000000000000000000
0
$ curl 'https://hyp4.duckdns.org/?func=slog&base=e&value=10&format=text'
1.8425417879229475398
0
$ curl 'https://hyp4.duckdns.org/?func=sroot&value=10+i&height=2&format=text'
2.5090560476756793287
5.1911352949733962782e-2
```

Pentation `b^^^h` with its two inverses, and the logarithmic zeration
`log_b(b^x + b^y)` with its inverse `log_b(b^x - b^y)`, which take three
numbers:

```console
$ curl 'https://hyp4.duckdns.org/?prec=30&func=pen&base=e&height=0.5&format=text'
1.63232474043606311847619515530
0
$ curl 'https://hyp4.duckdns.org/?func=plog&base=2&value=65536&format=text'
3.0000000000000000000
0
$ curl 'https://hyp4.duckdns.org/?func=proot&value=27&height=2&format=text'
2.4266571960836675835
0
$ curl 'https://hyp4.duckdns.org/?func=lzer&x=2&y=3&base=e'
{"func":"lzer","prec":20,"x":"2","y":"3","base":"e","result":"value","re":"3.3132616875182228340","im":"0","seconds":0.003,"cached":false,"command":"tet --lzer 20 2 3 e"}
$ curl 'https://hyp4.duckdns.org/?func=lzer&x=3&y=3&base=2&format=text'
4.0000000000000000000
0
$ curl 'https://hyp4.duckdns.org/?func=lzinv&x=4&y=3&base=2&format=text'
3.0000000000000000000
0
$ curl 'https://hyp4.duckdns.org/?func=lzer&x=1+2i&y=3-i&base=2+i&format=text'
3.0315466347330823953
-9.5685421095118063296e-1
$ curl 'https://hyp4.duckdns.org/?prec=25&func=lzer&x_re=1&x_im=2&y_re=3&y_im=-1&base_re=2&base_im=1&format=text'
3.031546634733082395349994
-9.568542109511806329556080e-1
```

Complex numbers, the four real parts of two numbers, expressions with
constants, functions and tetration inside:

```console
$ curl 'https://hyp4.duckdns.org/?func=tet&base=1.5+0.5i&height=1+0.7i&format=text'
1.1766384980936338172
6.0310294707303037947e-1
$ curl 'https://hyp4.duckdns.org/?prec=25&func=tet&base_re=1.5&base_im=0.5&height_re=1&height_im=0.7&format=text'
1.176638498093633817179947
6.031029470730303794686848e-1
$ curl 'https://hyp4.duckdns.org/?prec=30&func=tet&base=sqrt(2)&height=pi/e&format=text'
1.45708085024716451232466512408
0
$ curl 'https://hyp4.duckdns.org/?prec=30&func=tet&base=2^^0.5&height=ate(2,65536)/3&format=text'
1.56421525081821576076299857261
0
$ curl -G 'https://hyp4.duckdns.org/' --data-urlencode 'func=tet' --data-urlencode 'base=e^(1/e) + 0.1' --data-urlencode 'height=3/2' --data-urlencode 'format=text'
1.7593446795494862551
0
```

Any number of digits can be asked for; the server has no largest precision
of its own:

```console
$ curl 'https://hyp4.duckdns.org?prec=200&func=tet&base=1.444&height=9'
{"func":"tet","prec":200,"base":"1.444","height":"9","result":"value","re":"2.2791412188531754024460487965958041708527538273069445476337342180440070509188713438062245659382130472041611891989358361727705638706900687129222349315267379433861405147533581204785062424936783900850502","im":"0","seconds":0.004,"cached":false,"command":"tet 200 1.444 9"}
$ curl -s 'https://hyp4.duckdns.org/?prec=100000&func=tet&base=1.444&height=9&format=text' | wc -c
  100004
```

What `tet` refuses, and what is not a request for a computation:

```console
$ curl 'https://hyp4.duckdns.org/?func=tet&base=2&height=x'
{"func":"tet","prec":20,"base":"2","height":"x","error":"invalid number \"x\": unknown name x (an input has no variables; --help lists the constants)","status":422,"seconds":0.004,"cached":false,"command":"tet 20 2 x"}
$ curl 'https://hyp4.duckdns.org/?func=tet&base=2'
{"error":"func=tet takes base and height, or base_re, base_im, height_re and height_im","status":400}
$ curl 'https://hyp4.duckdns.org/?func=tet&base=2&height=3&prec=0'
{"error":"prec is the number of digits, a whole number from 1 on, not \"0\"","status":400}
```

A calculation that takes longer than the two minutes a request waits; the
last reply has 300 digits:

```console
$ curl 'https://hyp4.duckdns.org/?prec=300&func=tet&base=2&height=0.51&format=text'
running: the calculation is taking longer than 2 minutes and continues on this server: ask the same again later for the result; it may take up to 3 hours
$ curl 'https://hyp4.duckdns.org/?prec=300&func=tet&base=2&height=0.51&format=text'
running: this calculation is already running, for 2 min 25 s now: allow it up to 3 hours to complete and ask the same again for the result
$ curl 'https://hyp4.duckdns.org/?prec=300&func=tet&base=2&height=0.51&format=text'
1.46850203312048047550161815289101885815248225760477496374185862244737525454441844516356899578403946925...
0
```

Plain HTTP only shows the way:

```console
$ curl -s -o /dev/null -w '%{http_code} %{redirect_url}\n' 'http://hyp4.duckdns.org/?func=tet&base=2&height=3'
308 https://hyp4.duckdns.org/?func=tet&base=2&height=3
$ curl -sL 'http://hyp4.duckdns.org/?func=tet&base=2&height=3&format=text'
16.000000000000000000
0
```

## The page

`https://hyp4.duckdns.org/` is a form: the precision (20 digits unless
changed), the function, its numbers as complex numbers or as their real and
imaginary parts, and the buttons `Calculate` and `Stop`. The functions are `tet`, `ate`
and `ssrt` (the tetration `b^^h` and its two inverses), `pen`, `plog` and
`proot` (the pentation `b^^^h` and its two inverses), each with two
numbers, and `lzer` and `lzinv`, the logarithmic zeration
`log_b(b^x + b^y)` and its inverse `log_b(b^x - b^y)`, with three: the two
operands and the base, which starts as `e`. A note under the choices says
that the logarithmic zeration is not of the family of addition,
multiplication, powers, tetration and pentation, whose zeration is
`a∘b = b + 1` with the inverse `c - 1`. The result is shown below the form with the
`tet` command that computed it and the address of the same request to the
API. Below the form are links to this documentation, to the thread about
the page on the Tetration Forum
([Tetration online calculator](https://tetrationforum.org/showthread.php?tid=1830))
and to the two viewers that plot with `tet`,
[tet-line](https://github.com/lukaszgryglicki/tet-line) and
[rust-opengl-complex-drawer](https://github.com/lukaszgryglicki/rust-opengl-complex-drawer).

`Stop` ends the calculation of exactly what the form says, if it runs: the
function, the precision and the numbers as they are written
(`GET /?format=html&...&stop=1`, [Stopping a calculation](#stopping-a-calculation)).
It calculates nothing and stops nothing else, so who does not know the
values of a calculation cannot stop it. The page of a calculation that
takes longer has the link `stop this calculation` for the same. The form
of `symbolic-math` has the same button, for the run of exactly its inputs
and options. At its end the page has links to the views of the server: what
it is asked for, what it keeps and what runs now
([The journal and its views](#the-journal-and-its-views)).

Below each field stands what its number may be for the chosen function:
the bases, heights and values that `tet` computes it for (the table of
`tet --help`; the README of `tet`, § 3.4 and § 8, says why). Under the
fields the line `What each function takes` unfolds the same for all the
functions at once. With a script the lines below the fields are taken from
that list when another function is chosen; without one the server writes
them with the fields.

The page needs no JavaScript. Its form is sent to the server as it is
(`GET /?format=html&prec=20&func=tet&numbers=2&base=2&height=0.5`), and the
server answers with the same page with the result in it. It works in text
browsers:

```console
$ links -dump 'https://hyp4.duckdns.org/?format=html&prec=20&func=ate&numbers=2&base=2&value=65536'
[...]
   Calculate

Result: the height

   real part
           4.0000000000000000000

   imaginary part
           0

   computed in 1.843 s, returned from the cache
   command: tet --ate 20 2 65536
   API: /?prec=20&func=ate&base=2&value=65536
[...]
```

Without JavaScript:

* The fields of the numbers follow the choices of the function and of
  the kind of arguments when the form is sent. The button `Show the fields
  of this choice` does only that; `Calculate` after another choice shows the
  new fields first, with what was typed kept where the names stay.
* A calculation that is not ready after two minutes is shown as `Still
  calculating`. The page then asks again every five seconds by itself
  (`<meta http-equiv="refresh">`). `lynx` and `links` show a link for that
  at the top instead (`links -html-auto-refresh 1` follows it by itself),
  and the page has the links `Ask again now` and `stop this calculation`.
* `Stop` is a second button of the form: it sends the fields with `stop=1`,
  and the server answers with the page that says what was stopped.
* In the address of such a page a space is a `+` and a plus sign is `%2B`,
  as every browser writes a form.

With JavaScript the page is the same, and `app.js` saves the reloads: the
fields change at once, the result is taken out of the page that the server
answers with and put into the page that is shown, and a calculation that
takes longer is asked for again every five seconds. The address bar holds
the address of the form, so that a reload or a bookmark shows the same
result.

## The API

`GET /?func=...` (or `GET /api?func=...`) with these parameters:

| Parameter | Meaning |
|---|---|
| `func` | `tet`: the value `b^^h`; `ate` or `slog`: the height `h` with `b^^h = z`; `ssrt` or `sroot`: the base `b` with `b^^h = z`; `pen`: the value `b^^^h`; `plog`: the height `h` with `b^^^h = z`; `proot`: the base `b` with `b^^^h = z`; `lzer`: the value `log_b(b^x + b^y)`; `lzinv`: the value `log_b(b^x - b^y)` |
| `prec` | decimal digits of the result, a whole number from 1 on; 20 when it is left out |
| `base`, `height` | the two numbers of `tet` and of `pen`, each complex |
| `base`, `value` | the two numbers of `ate` / `slog` and of `plog` |
| `value`, `height` | the two numbers of `ssrt` / `sroot` and of `proot` |
| `x`, `y`, `base` | the three numbers of `lzer` and of `lzinv`: the two operands and the base, each complex |
| `base_re`, `base_im`, ... | the form with real numbers: each number as a real and an imaginary part, each of them real (four numbers, six for `lzer` and `lzinv`: `x_re`, `x_im`, `y_re`, `y_im`, `base_re`, `base_im`) |
| `format` | `json` (the default), `text`, or `html`: the page with the result, as its form asks for it |
| `stop` | `1`: nothing is calculated; the calculation of exactly these values is stopped, if it runs ([Stopping a calculation](#stopping-a-calculation)) |

Each number is a number or a constant expression of `tet` (README § 3.2):
`2`, `1.5+0.5i`, `pi/e`, `e^(1/e)`, `2^^0.5`, `ate(2, 16)`. In the query a
`+` is a plus sign, so that `base=2+i` can be typed by hand; a space is
`%20`, and `%2B` is a plus sign as well. (With `format=html` the query is
read as a browser writes a form: there a `+` is a space.)

Pentation and the logarithmic zeration (README § 3.4) are functions of the
API like the tetration: `func=pen`, `plog`, `proot` run `tet --pen`,
`--plog`, `--proot`, and `func=lzer`, `lzinv` run `tet --lzer`, `--lzinv`
with their three numbers. The logarithmic zeration is not of the family of
addition, multiplication, powers, tetration and pentation: the zeration of
that family is `a∘b = b + 1` with the inverse `c - 1`, which has no `func`
(inside a number it is `zer(a, b)` and `zlog(a, c)`: `base=zer(0,41)` is
the number 42). The base of `lzer` and `lzinv` has to be given; the page
starts it as `e`, and with the base `2` the zeration of `x` and `x` is
`x + 1`. The words that `tet` reads as flags (`--pen`, `--lzer`, `-q`, ...)
are refused as numbers.

`re` and `im` are the two lines of `tet`, as strings so that no digit is
lost; `result` says what they are (`value`, `height` or `base`; `value` for
`lzer` and `lzinv`); `seconds`
is the time `tet` took; `command` is the command line to run by hand. An
error has `error` and `status` instead of the result; in the text format it
is one line `error: ...`.

| Status | Meaning |
|---|---|
| 200 | the result |
| 202 | the calculation is not ready and continues: ask the same again later |
| 400 | the request is not a computation: a missing or unknown parameter, a precision that is not a whole number from 1 on |
| 409 | the calculation was stopped while the request waited for it: somebody asked with `stop=1` for exactly its values. The same request again calculates it |
| 422 | `tet` refused the input or found no answer; `error` is its message |
| 503 | all slots are busy calculating: try again later |
| 504 | no result within the time limit of a calculation |
| 500 | anything else, for instance a `tet` that the system stopped at its memory limit, or a result of more than 16 MiB |

A page (`format=html`) always has the status 200 and says the status of the
API in its text, as in `... (HTTP 422)`.

Replies of the API carry `X-Cache: HIT` (the outcome was kept), `MISS` (this
request started the calculation) or `WAIT` (an earlier one had),
`Cache-Control: no-store` and `Access-Control-Allow-Origin: *`. The other
paths: `/help` is the usage text of `tet`, `/stats` the counters and limits
of the server as JSON, `/status` the same as text, `/healthz` answers `ok`.
`/cache` lists what the cache holds ([The cache](#the-cache)); `/summary`,
`/log`, `/users` and `/running` say what the server is asked for and what
runs now, and `/views` lists their options
([The journal and its views](#the-journal-and-its-views)).

## symbolic-math

The right half of the page (below `tet` on a narrow screen) runs
`symbolic-math`: a field for its inputs, one a line, the number of digits,
the choice of what a result shows (the exact form and its numeric value, the
numeric value only, the exact form only) and of the numbers (complex, real
only, quaternions), and the buttons `Calculate` and `Stop`. An input is what follows
`symbolic-math` on its command line: an expression to simplify, an equation
to solve, a command. The inputs of one run share their definitions. Below
the form are examples, each a link that runs it, and the result: what the
program printed, the files that it wrote, the command to run by hand and the
address of the same request to the API. Like the form of `tet` it needs no
JavaScript and works in `links` and `lynx`: the form is sent as it is
(`GET /sm?format=html&expr=...`), and a run that takes longer is asked for
again by the page itself.

Under the named examples is a line that opens a box with every line of
examples of `symbolic-math --help` (the server reads them from the help of
the program that is installed, so they are those of that version): under
each heading of the help its lines, and a click on a line runs it, with the
options of the line (`-d 50`, `-n`, `-e`, `-r`, `-q`) as the choices of the
form; an option that the form has no choice for (`--roots 5`, `--terms N`,
`-v`, `--debug`) is the statement that does the same in front of the input
(`roots = 5; ...`). The box scrolls, so the page stays short. It is a page of its own,
`/sm/examples`, in a frame: without JavaScript a click loads the page of the
programs with the result, with it the page stays.

```console
$ curl 'https://hyp4.duckdns.org/sm?expr=x^2-5x%2B6=0&format=text'
x = 2
x = 3
$ curl 'https://hyp4.duckdns.org/sm?expr=integrate(x^2*e^(-x),x,0,inf)%0A2^^0.5&format=text'
2
1.4587818160364217006839716610386
$ curl 'https://hyp4.duckdns.org/sm?expr=N(pi)&digits=50&mode=numeric'
{"expr":"N(pi)","digits":50,"mode":"numeric","domain":"complex","output":"3.1415926535897932384626433832795028841971693993751\n","files":[],"ok":true,"id":"...","seconds":0.004,"cached":false,"command":"symbolic-math -d 50 -n 'N(pi)'"}
```

`GET /sm?expr=...` takes these parameters:

| Parameter | Meaning |
|---|---|
| `expr` | the inputs, one a line (`%0A` between them), 8000 bytes at most; a line that begins with `#` is a remark |
| `digits` | significant digits, 1 to 1000000; without it 32, or as many as a number of the inputs has |
| `mode` | `both` (the default): the exact form and its numeric value; `numeric`; `exact` |
| `domain` | `complex` (the default), `real` or `quaternion` |
| `format` | `json` (the default), `text`: the output as the program prints it, or `html`: the page with the result |
| `stop` | `1`: nothing is run; the run of exactly these inputs and options is stopped, if it runs ([Stopping a calculation](#stopping-a-calculation)) |

The JSON reply has `output`, the text that the program printed, with the
errors of single inputs among the results where they happened; `ok`, false
when an input ended with an error (the status is 422 then); `files`, the
files that the run wrote, each with its `name`, its size in `bytes` and its
`url`; `id`, the name of the run in those addresses; `seconds`, `cached` and
`command`. The statuses 202, 400, 409, 500, 503 and 504 mean what they mean
for `tet`.

**Pictures and other files.** `save_png("plot.png", plot(sin(x)/x, x, -20, 20), width = 900)`,
`save_jxl("walk.jxl", walk(pi, 10, 10000))`, `imwrite`, `writematrix` and
`writetable` write files. The page shows a PNG picture and has a link to
download every file; a JPEG XL picture is only downloaded, because few
browsers show the format.

```console
$ curl -g 'https://hyp4.duckdns.org/sm?expr=save_png("p.png",plot(sin(x),x,0,7),width=300)'
{...,"output":"saved p.png: PNG, 300 x 225 pixels, 8 bits, RGB, level 9, 4287 bytes\n","files":[{"name":"p.png","bytes":4287,"url":"/sm/file/0f6f.../p.png"}],"ok":true,"id":"0f6f...",...}
$ curl -O 'https://hyp4.duckdns.org/sm/file/0f6f.../p.png'
```

| Path | What it is |
|---|---|
| `/sm` | the page; with `expr` the API |
| `/sm/file/ID/NAME` | a file of the run `ID`; with `?download=1` as a download |
| `/sm/output/ID` | what the run printed, as a text file to download |
| `/sm/help` | the whole of `symbolic-math --help`, an example of every kind of operation, as a page; `/sm/help.txt` as text |
| `/sm/examples` | every line of examples of that help as a link that runs it on the page |
| `/sm/functions`, `/sm/constants`, `/sm/units` | the lists that the program prints with these options |

A file is there as long as the cache keeps its run; after that its address
answers 404, and the same request computes it again.

**How a run is made.** Every run is one `symbolic-math` process, started in
a new directory of its own under the temporary directory of the system,
which is removed when the run has ended; the files that it left there are
kept with the output, in the same cache in memory as the results of `tet`
(32 files and 48 MiB of one run at most, 4 MiB of output). The process gets
its inputs on its standard input and an environment of its own:
`SYMBOLIC_MATH_SANDBOX`, with which the program reads and writes nothing
but plain file names of its directory, `PATH` with the directory of `tet`
first, `HOME` and `TMPDIR`. It shares everything else with the calculations
of `tet`: the slots (`TET_WEB_JOBS`), the time limit (`TET_WEB_TIMEOUT`,
which ends the process and every `tet` that it started), the time a request
waits, the memory limit and the niceness. No file of the system can be
larger than 64 MiB for it.

`TET_WEB_SM` names the program (`symbolic-math` on the search path unless
set). A server that does not find it serves `tet` alone and says so in the
part of the page; a `TET_WEB_SM` that is set and cannot be run ends the
server at its start. `web/deploy.sh` copies a static binary to the machine
(`SYMBOLIC_MATH=path`, or the one that `make static` built in a checkout of
symbolic-math next to this repository), next to `tet` and `tet-web`, and
`web/freebsd/install.sh` puts it at `/usr/local/bin/symbolic-math`.

## Calculations that take longer

A calculation runs in the server, not in the request that started it: it
ends with its result, with a refusal of `tet` or at the time limit
(`TET_WEB_TIMEOUT`, three hours), whether or not anybody still waits. The
requests for it wait until it is `TET_WEB_WAIT` old (two minutes), counted
from the first request. If it is not ready then, and for every request that
comes later, the reply has the status 202:

```
{"func":"tet","prec":300,"base":"2","height":"0.51","running":true,"message":"this calculation is already running, for 2 minutes now: allow it up to 3 hours to complete and ask the same again for the result","status":202,"running_seconds":120.923,"limit_seconds":10800,"cached":false,"command":"tet 300 2 0.51"}
```

In the text format it is the one line `running: ...`. The same request
again never starts the calculation a second time: it finds it running, or
finds its outcome in the cache.

At most `TET_WEB_JOBS` calculations run at a time: as many as the machine
has processors, and four at least. There is no queue. While all slots are
taken, a new calculation is turned away at once, and that is not kept: the
same request a little later is calculated.

```console
$ curl -si 'http://127.0.0.1:8080/?prec=130&func=tet&base=2&height=0.75&format=text' | grep -i -e '^HTTP' -e '^x-cache' -e '^error'
HTTP/1.1 503 Service Unavailable
X-Cache: MISS
error: all slots are busy calculating; try again later
$ curl 'http://127.0.0.1:8080/?prec=130&func=tet&base=2&height=0.75'
{"func":"tet","prec":130,"base":"2","height":"0.75","error":"all slots are busy calculating; try again later","status":503,"cached":false,"command":"tet 130 2 0.75"}
```

A calculation that the time limit stopped is kept as such, so that the same
request is answered at once instead of running for hours again; it is
calculated again once the limit has been raised.

### Stopping a calculation

A calculation that runs is stopped by the same request with `stop=1`, which
is what the button `Stop` of the page sends. Such a request calculates
nothing. It stops the calculation of exactly its values, and no other: the
function, the precision and the numbers as they are written (`0.5` and
`1/2` are two calculations, and so are `base=2` and `base_re=2&base_im=0`).
So nobody stops a calculation without knowing exactly what it calculates,
and the views of the server do not tell the numbers of a calculation while
it runs ([The journal and its views](#the-journal-and-its-views)). The
reply has the status 200 and says what happened:

```
{"func":"tet","prec":1500,"base":"2","height":"0.5","stopped":true,"message":"the calculation of exactly these values had run for 4 s and was told to stop","running_seconds":4.020,"command":"tet 1500 2 0.5"}
{"func":"tet","prec":1500,"base":"2","height":"1/2","stopped":false,"message":"no calculation of exactly these values is running: nothing was stopped","command":"tet 1500 2 1/2"}
```

In the text format it is one line, `stopped: ...` or `not running: ...`;
with `format=html` it is the page with that text. The program ends within
a quarter of a second, with everything that it started. The requests that
waited for the calculation get the status 409 (`the calculation was stopped
on request after 4 s; ask again to calculate it`), and nothing of it is
kept: the same request without `stop` calculates it again. `/sm` takes
`stop=1` in the same way, for the run of exactly its inputs and options.
The log has both:

```
2026-12-02T09:20:11Z 198.51.100.9 GET /?prec=1500&func=tet&base=2&height=1/2&stop=1 -> 200 0.000s STOP tet 1500 2 1/2: nothing to stop
2026-12-02T09:20:12Z 198.51.100.9 GET /?prec=1500&func=tet&base=2&height=0.5&stop=1 -> 200 0.000s STOP tet 1500 2 0.5: told to stop after 4 s
2026-12-02T09:20:12Z - DONE tet 1500 2 0.5 -> 409 4.028s: the calculation was stopped on request after 4 s; ask again to calculate it
```

## No calculation outlives its limit

Nothing that the server starts runs for ever, and nothing runs longer than
`TET_WEB_TIMEOUT` by more than a moment, whatever happens to the server
meanwhile. Four things see to that, each of them without the others:

1. **The server stops a calculation at its limit.** It looks at each one
   four times a second, and at the limit it ends the whole process group of
   the calculation: `symbolic-math` runs `tet` for a tetration, and that
   `tet` ends with it. The reply and the log say `no result within 6 hours,
   the limit of this server`, and that is kept.
2. **The kernel ends a calculation when the server ends** (Linux and
   FreeBSD): each one asks, when it starts, for the signal that tells the
   death of its parent.
3. **The guard ends what is left when the server has ended.** The server
   starts one more process, `tet-web --guard`, in a process group of its
   own, and tells it the process group of every calculation that starts
   and of every one that ends. The guard does nothing but read that pipe.
   When the pipe closes, because the server was stopped, replaced by a new
   version, ended by the system or by a fault of its own, the guard ends
   every group that is left, takes away the directory in which the runs of
   `symbolic-math` were writing, and ends itself. That reaches what the
   kernel does not: a `tet` whose `symbolic-math` is gone already, and
   every calculation on macOS. A guard that has ended is started again
   with the next calculation.
4. **The kernel bounds the processor time** of every calculation and of
   everything that it starts (`RLIMIT_CPU`): twice what it can use within
   the limit, and a minute, that is `2 × TET_WEB_TIMEOUT × threads + 60`
   seconds. The threads are those that `tet` runs: one without
   `TET_WEB_THREADS`, that many with it, and all processors of the machine
   when it is 1, which is what `TET_MT=1` means to `tet`; for
   `symbolic-math` they are the processors of the machine. This holds with
   no other process there at all. It is twice the limit so that a limit
   that is raised while a calculation runs lets it go on, up to twice
   what the limit was when it started. At that time the kernel ends the
   process and says why (the signal `SIGXCPU`): the server answers and
   logs `no result within ...`, with the time that the calculation had,
   and the same request is then calculated again, under the limit of now.
   Ten seconds of processor time for each thread later the kernel would
   end, without a word, a process that had not ended then.

A calculation also has no core file, and `symbolic-math` no file of the
system that is larger than 64 MiB.

This is a server with a limit of 20 seconds (`TET_WEB_TIMEOUT=20`,
`TET_WEB_WAIT=3`) and the real programs, in `/tmp/tw/bin`. Two calculations
that cannot end in that time are asked for as a proxy passes them on for
two clients: one of `tet`, and one of `symbolic-math`, which runs a `tet`
of its own. The third column of the processes is their group:

```console
$ curl -s -H 'X-Forwarded-For: 203.0.113.5' 'http://127.0.0.1:18080/?func=ssrt&value=652&height=-0.47&format=text'
running: the calculation is taking longer than 3 s and continues on this server: ask the same again later for the result; it may take up to 20 s
$ curl -s -H 'X-Forwarded-For: 198.51.100.9' 'http://127.0.0.1:18080/sm?expr=ssrt(652,-0.47)&format=text'
running: the calculation is taking longer than 3 s and continues on this server: ask the same again later for the result; it may take up to 20 s
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh running
2 calculations run, at most 16 at a time; each may take 20 s and is stopped then
   running        left  client        calculation
       6 s        13 s  203.0.113.5   f=ssrt prec=20 height=-0.47 value=652
       3 s        16 s  198.51.100.9  f=symbolic-math expr='ssrt(652,-0.47)'
$ ps -ax -o pid,ppid,pgid,etime,time,command | awk '$6 ~ "^/tmp/tw/bin/"'
29523 29373 29373        04:58      0:00.04 /tmp/tw/bin/tet-web
30002 29523 30002        04:58      0:00.00 /tmp/tw/bin/tet-web --guard
76598 29523 76598        00:06      0:06.01 /tmp/tw/bin/tet -q --ssrt 20 652 -0.47
78241 29523 78241        00:03      0:00.00 /tmp/tw/bin/symbolic-math
78317 78241 78241        00:03      0:03.00 /tmp/tw/bin/tet -q --sroot 36 652 0 -0.47 0
$ sleep 19; ps -ax -o pid,ppid,pgid,etime,time,command | awk '$6 ~ "^/tmp/tw/bin/"'
29523 29373 29373        05:17      0:00.04 /tmp/tw/bin/tet-web
30002 29523 30002        05:17      0:00.00 /tmp/tw/bin/tet-web --guard
$ grep "DONE.*652" /tmp/tw/log
2026-11-30T14:58:55Z - DONE tet --ssrt 20 652 -0.47 -> 504 20.000s: no result within 20 s, the limit of this server; tet itself has no limit: build it and run the command
2026-11-30T14:58:58Z - DONE symbolic-math 'ssrt(652,-0.47)' -> 504 20.001s: no result within 20 s, the limit of this server; tet itself has no limit: build it and run the command
$ ls -d /tmp/tet-web-sm-*
ls: /tmp/tet-web-sm-*: No such file or directory
```

And the server ended at once, with no chance to end anything itself, while
two calculations run:

```console
$ curl -s -o /dev/null -H 'X-Forwarded-For: 203.0.113.5' 'http://127.0.0.1:18080/?func=ssrt&value=653&height=-0.47' &
$ curl -s -o /dev/null -H 'X-Forwarded-For: 198.51.100.9' 'http://127.0.0.1:18080/sm?expr=ssrt(653,-0.47)' &
$ sleep 5; ps -ax -o pid,ppid,pgid,etime,command | awk '$5 ~ "^/tmp/tw/bin/"'
16534 29523 16534        00:05 /tmp/tw/bin/symbolic-math
16608 29523 16608        00:05 /tmp/tw/bin/tet -q --ssrt 20 653 -0.47
16609 16534 16534        00:05 /tmp/tw/bin/tet -q --sroot 36 653 0 -0.47 0
29523 29373 29373        05:33 /tmp/tw/bin/tet-web
30002 29523 30002        05:33 /tmp/tw/bin/tet-web --guard
$ ls -d /tmp/tet-web-sm-*/*
/tmp/tet-web-sm-29523/run-3-291115952
$ kill -9 29523; sleep 1; ps -ax -o pid,ppid,pgid,etime,command | awk '$5 ~ "^/tmp/tw/bin/"'
$ ls -d /tmp/tet-web-sm-*
ls: /tmp/tet-web-sm-*: No such file or directory
```

`web/server/tests/server.rs` has these cases as tests
(`what_a_calculation_started_ends_with_it_at_the_time_limit`,
`nothing_that_was_calculating_outlives_the_server`,
`the_kernel_bounds_the_processor_time_of_a_calculation`,
`a_calculation_that_used_up_its_processor_time_ran_into_the_limit`).

## The cache

Finished computations are kept in memory and nowhere else: a restart of the
server begins with an empty cache. The same request again is answered at
once (`"cached":true`, `X-Cache: HIT`). Kept are results, the refusals of
`tet`, which are the same whenever they are repeated, and the calculations
that the time limit stopped; a busy server or a failure is not kept. `ate`
and `slog`, and `ssrt` and `sroot`, share their entries, and so do the API
and the page; arguments are compared as they were written, so `2` and `2.0`
are two entries. The cache holds at most `TET_WEB_CACHE_MB` (1024 MiB
unless set): that much memory is not set aside, it is used as the results
come, and beyond it the entries used longest ago are dropped.

`GET /cache` lists the entries, one a line: the function, the precision and
the three numbers of the function in the order base, height, value, of
which two are as they were asked for and the third is the result. A
complex result of two complex numbers is one number (`1.17+6.03e-1i`); of
four real numbers the result has its two parts as well (`value_re`,
`value_im`). A word that a shell would not take as it is stands in quotes.
The kept entries come first, from the one used longest ago to the one used
last, then the calculations that run:

```console
$ curl -s http://127.0.0.1:8080/cache
f=ate prec=20 base=2 height=4.0000000000000000000 value=65536
f=tet prec=20 base=1.5+0.5i height=1+0.7i value=1.1766384980936338172+6.0310294707303037947e-1i
f=tet prec=20 base_re=1.5 base_im=0.5 height_re=1 height_im=0.7 value_re=1.1766384980936338172 value_im=6.0310294707303037947e-1
f=ssrt prec=20 base=2.0000000000000000000 height=3 value=16
f=tet prec=20 base=x height=0.5 error='invalid number "x": unknown name x (an input has no variables; --help lists the constants)'
f=tet prec=15 base=0.2+0.4i height=2.5-i value=2.01498533063010-9.63361309384064e-1i
f=tet prec=300 base=2 height=0.51 running=147s
```

The listing is one of the views of the server, for everybody unless the
setting `TET_WEB_VIEWS` is `local`
([The journal and its views](#the-journal-and-its-views)). A request that
comes from the machine of the server itself, and that no proxy passed on,
is shown all of it. Every other request, one with a header by which a
proxy names its client (`X-Forwarded-For` and its kin, `Forwarded`, `Via`,
`X-Real-IP`; Caddy sets such headers on everything that it passes on), is
shown a calculation that still runs without its numbers, with which it
could be stopped:

```
f=tet prec=300 running=147s (its numbers are not shown while it runs)
```

With an option the same address shows the kept entries as a table, by how
they were used: how often each was found (`hits`), how long the program
ran for it, the time that the hits did not take again (`saved s`: its time,
as often as it was found), its size, when it was kept and when it was found
last. `sort=` is `hits` (the ones found most often first), `longest` (the
ones that took longest), `saved`, `size`, `new`, `old` or `used` (found
last); `top=N` shows so many (50, `all` for all), `program=tet` or `sm`
only those of one program, `min=SECONDS` only what took at least so long,
`format=tsv` the fields between tabs. `/cache?stats=1` is the cache in
numbers: the share of the requests for a calculation that it answered (the
hit ratio), and what is kept, by program. Both are for whom the listing
is; `web/ctl.sh cache` with options asks for them (here of a
server run by hand, which [The journal and its views](#the-journal-and-its-views)
says more about):

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh cache sort=hits top=3
# 3 of 7 kept entries, the ones found most often first; 0 calculations run now (/running)
hits  seconds  saved s  bytes  kept                  found last            entry
   2    0.373    0.746    302  2026-11-30T14:48:51Z  2026-11-30T14:48:55Z  f=tet prec=20 base=2 height=0.5 value=1.4587818160364217007
   1    0.584    0.584    308  2026-11-30T14:48:51Z  2026-11-30T14:48:55Z  f=ate prec=20 base=2 height=4.0000000000000000000 value=65536
   0   20.000    0.000    292  2026-11-30T14:49:12Z  2026-11-30T14:49:12Z  f=ssrt prec=20 height=-0.47 value=650 error='no result within 20 s, the limit of this server; tet itself has no limit: …
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh cache sort=longest top=3
# 3 of 7 kept entries, the ones that took longest first; 0 calculations run now (/running)
hits  seconds  saved s  bytes  kept                  found last            entry
   0   20.000    0.000    292  2026-11-30T14:49:12Z  2026-11-30T14:49:12Z  f=ssrt prec=20 height=-0.47 value=650 error='no result within 20 s, the limit of this server; tet itself has no limit: …
   0    0.787    0.000    336  2026-11-30T14:48:52Z  2026-11-30T14:48:52Z  f=symbolic-math expr='2^^0.5' lines=1 files=0
   1    0.584    0.584    308  2026-11-30T14:48:51Z  2026-11-30T14:48:55Z  f=ate prec=20 base=2 height=4.0000000000000000000 value=65536
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh cache stats
the cache keeps 7 results in 2312 of 1073741824 bytes; 0 calculations run now
since the server started, of 10 requests for a calculation:
         3  hits     30.0 %  answered from the cache
         7  misses   70.0 %  calculated
         0  waits     0.0 %  waited for a calculation that already ran
0 kept results were dropped for room

program  kept  bytes  hits  found again  calculated s  saved s  longest s
tet         4   1263     3            2        20.959    1.330     20.000
sm          3   1049     0            0         0.793    0.000      0.787
all         7   2312     3            2        21.752    1.330     20.000

hits: how often the kept results were found; found again: how many of them
were found at all; calculated s: the time that the programs ran for what is
kept; saved s: the time that the hits did not take again (the time of each
result, as often as it was found). What the time limit stopped is kept too,
with the limit as its time: it would be stopped again, after as long.
```

## The counter

The foot of the page says how many requests for a calculation were made to
`tet` and to `symbolic-math` since the counting began, and from how many
different clients; `/stats` has the same numbers as `counted`, with the
clients of each program, and `/status` has them as a line. A request counts
when a program was asked for it or its result came from the cache, on the
page or at the API; what was refused before it reached a program, the pages
themselves and a page that only looks whether its calculation has ended do
not count. A client is the address that a request came from (the one that
the proxy names), an IPv6 address with its first 64 bits.

With `TET_WEB_COUNTER=file` the counts are written to that file a few
seconds after they change, and the next start goes on from them: the
service of FreeBSD keeps them in `/var/db/tet-web/counter`. The file holds
the two counts and, for each client, a hash of its address made with a
secret of the file: the addresses are not in it. Remove the file, with the
server stopped, to count from 0 again. A file that the server cannot
understand is set aside as `counter.unread`, and the log says so. At most
200000 clients are told apart; beyond them the page says "more than".

```console
$ curl -s https://hyp4.duckdns.org/stats
{"revision":"aee73a2+","uptime_seconds":346,"requests":1832,"running":0,"cache":{"entries":1818,"bytes":15365056,"hits":1,"misses":1818,"waits":0,"dropped":0},"counted":{"since":"2026-11-23T14:28:53Z","tet":15,"symbolic_math":3629,"clients":1,"tet_clients":1,"symbolic_math_clients":1,"more_clients":false},"limits":{"wait_seconds":300,"timeout_seconds":21600,"jobs":4}}
$ curl -s https://hyp4.duckdns.org/status | sed -n 2p
counted since 2026-11-23T14:28:53Z: 15 requests to tet from 1 client, 3629 to symbolic-math from 1, 1 client in all
```

## Settings

`tet-web` takes no arguments to serve. Eleven settings are environment
variables, read when it starts:

| Variable | Default | Meaning |
|---|---|---|
| `TET_WEB_LISTEN` | `127.0.0.1:8080` | address to listen on |
| `TET_WEB_TET` | `tet` | the `tet` program: a path, or a name on `PATH` |
| `TET_WEB_SM` | `symbolic-math` | the `symbolic-math` program; without it on the machine the page has `tet` alone |
| `TET_WEB_CACHE_MB` | `1024` | the most memory for kept results, in MiB |
| `TET_WEB_REVISION` | none | text that the page and `/stats` show as the version |
| `TET_WEB_COUNTER` | none | the file that keeps the counts of the requests and of their clients over a restart; without it they begin at 0 |
| `TET_WEB_JOURNAL` | none | the file that keeps the requests, with what their senders said of themselves, over a restart ([the journal](#the-journal-and-its-views)); without it they are in memory and end with the server |
| `TET_WEB_HISTORY` | `100000` | how many requests the views have |
| `TET_WEB_HISTORY_MB` | `128` | the most memory for them, in MiB: of requests that are long the views have fewer |
| `TET_WEB_JOURNAL_MB` | `64` | the size in MiB at which the journal file is turned over; one older file stays |
| `TET_WEB_CONFIG` | none | the settings file |

The other eight can change while the server runs. They stand in the settings
file, one `NAME=value` a line (a `#` begins a comment), or in the
environment; the file is above the environment. The server reads the file
when it starts and looks at it every two seconds: what a changed file sets
is in use at once, without a restart, and the log says so. A file that
cannot be read as settings changes nothing, and the log says why.

| Setting | Default | Meaning |
|---|---|---|
| `TET_WEB_TIMEOUT` | `3h` | the longest that one calculation may take; it is stopped then. A calculation that runs when this changes gets the new limit |
| `TET_WEB_WAIT` | `120` | how long a request waits for its result |
| `TET_WEB_JOBS` | processors, at least 4 | calculations at a time |
| `TET_WEB_THREADS` | one | threads of one `tet` (its `TET_MT`) |
| `TET_WEB_MEMORY_MB` | unlimited | address space of one `tet` (Linux, FreeBSD) |
| `TET_WEB_NICE` | that of the server | niceness of each `tet`, up to 20 |
| `TET_WEB_OWN` | none | the addresses of the owner of the server, with commas between them: the views can leave the requests of these out. Each is a whole address (`203.0.113.7`), a beginning of addresses that ends with a `.` or a `:` (`203.0.113.`, `2001:db8:1:`), or a network (`2001:db8:1:2::/64`) |
| `TET_WEB_VIEWS` | `masked` | who is shown the views (`/summary`, `/log`, `/users`, `/cache`, `/running`, `/views`). `masked`: everybody, and a request that does not come from the machine itself sees the addresses of the clients cut short and a calculation that still runs without its numbers. `open`: everybody, as the machine itself sees them. `local`: the machine alone ([the views](#the-journal-and-its-views)) |

A time is a number of seconds, or of minutes, hours or days: `90`, `90m`,
`3h`, `2d`. [freebsd/tet-web.conf](freebsd/tet-web.conf) is the file that a
first installation puts on the machine: it sets six hours, five minutes,
two threads and 1024 MiB for each `tet`, and niceness 10. What the server
reads is the file on its machine, not the one in a checkout
([The other limits](#the-other-limits)).

The server speaks plain HTTP/1.1, one request per connection, and is meant
to listen on a local address behind a reverse proxy that faces the network
and speaks HTTPS.

## The log

The server writes one line for every request to its standard output: the
time (UTC), the client, the request, the status and the time the reply
took. A request for a calculation has more: whether the outcome was kept
(`HIT`), calculated for this request (`MISS`) or for an earlier one
(`WAIT`), the time `tet` took, the command, and the result after `=` or
the reason after `:`.

```
2026-11-14T14:53:49Z 4.1.4.150 GET /?func=ate&base=2&value=65536&format=text -> 200 1.721s MISS 1.721s tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-14T14:53:51Z 4.1.4.150 GET /?format=html&prec=20&func=ssrt&numbers=2&value=16&height=3 -> 200 0.000s HIT 0.005s tet --ssrt 20 16 3 = 2.0000000000000000000 0
2026-11-14T14:54:26Z 2001:41d0:801:2000::1082 GET /?func=tet&base=2&height=3&format=text -> 200 0.004s MISS 0.004s tet 20 2 3 = 16.000000000000000000 0
2026-11-14T15:02:15Z 4.1.4.150 GET /?prec=300&func=tet&base=2&height=0.51&format=text -> 202 120.001s MISS tet 300 2 0.51: still running after 2 minutes
2026-11-14T15:04:45Z - DONE tet 300 2 0.51 -> 200 270.574s = 1.46850203312048047550161815289101885815248225760477496374185862244737525454441844516356899578403946...(301 characters) 0
2026-11-14T15:06:09Z 127.0.0.1 GET /?prec=130&func=tet&base=2&height=0.75&format=text -> 503 0.000s MISS tet 130 2 0.75: all slots are busy calculating; try again later
2026-11-14T15:08:15Z - SETTINGS a request waits 2 minutes, a calculation may take 6 hours, 4 at a time, threads of one tet: one, its memory: 512 MiB, its niceness: 10
```

A run of `symbolic-math` has its command, the number of lines that it
printed and of files that it wrote, and its first line; `, with an error`
stands after the numbers when one of its inputs ended with an error (the
page shows such a run with the status of a page, the API with 422):

```
2026-11-30T14:48:52Z 2001:db8:1:2::10 GET /sm?format=html&expr=2%5E%5E0.5&digits=&mode=both&domain=complex -> 200 0.788s MISS 0.787s symbolic-math '2^^0.5' = 1 line(s), 0 file(s): 1.4587818160364217006839716610386
2026-11-30T14:48:52Z 2001:db8:1:2:ffff::1 GET /sm?format=html&expr=3%5E%5E%5E2&digits=&mode=both&domain=complex -> 200 0.004s MISS 0.003s symbolic-math '3^^^2' = 1 line(s), 0 file(s), with an error: error: expected a number, a name or `(`, found `^` at position 4
```

A number of more than 100 characters is cut to its beginning and its
length. `DONE` is the end of a calculation that no request waited for.
`STOP` is a request to stop a calculation
([Stopping a calculation](#stopping-a-calculation)).
`SETTINGS` is a change of the settings file. A request that only finds a
calculation still running, without having waited for it, has no line: a
page asks like that every five seconds.

## The journal and its views

The log says who asked for what. It does not say what asked: a person at a
browser, a script, a crawler, an assistant of a language model; nor where
the reader came from. The server keeps that in its journal: every request
that has a line in the log is an entry there, with what the request says
about its sender.

| Kept | From |
|---|---|
| the time, the client, the method, the path and query, the status, the seconds the reply took, the length of the reply | the request and its reply |
| the program, the command, how the request came to its calculation (`HIT`, `MISS`, `WAIT`), how that ended, the seconds the program ran, the result or the reason | what the log says of the calculation |
| the agent | `User-Agent` |
| the page that the request came from; of a page of the site itself only the path | `Referer` |
| the origin | `Origin` |
| the languages of the reader | `Accept-Language` |
| how a browser made the request (`same-origin/navigate/document`) | `Sec-Fetch-Site`, `Sec-Fetch-Mode`, `Sec-Fetch-Dest` |
| the protocol and the encryption (`HTTP/2.0 tls1.3`) | `X-Request-Proto` and `X-Request-Tls`, which the proxy sets ([freebsd/Caddyfile.domain](freebsd/Caddyfile.domain)) |

The end of a calculation that no request waited for any more (`DONE` in the
log) is an entry as well. It is no request: it has the client of the
request that had started the calculation, and what that one said of itself,
and the time that the program ran.

The last `TET_WEB_HISTORY` entries (100000) are in memory, in at most
`TET_WEB_HISTORY_MB` MiB (128). Every text of an entry has a longest
length, 2048 characters for the path and query and 512 for each of the
others: a client decides how long what it sends is, and the memory of the
server does not depend on that. With
`TET_WEB_JOURNAL=file` each entry is also a line of that file, its fields
between tabs, and the server reads the file when it starts: the views do
not begin anew with a restart. The file is for its owner alone (mode
0600), since it has the addresses of the clients. When it has grown to
`TET_WEB_JOURNAL_MB` (64 MiB) it becomes `file.1`, in the place of the one
before, and a new one begins; both are read at the start. The service of
FreeBSD keeps it in `/var/db/tet-web/journal`.

**What sent a request** is told from its agent and from the `Sec-Fetch`
headers, which browsers send and other programs do not:

| Kind | What it is |
|---|---|
| `browser` | the agent of a browser with `Sec-Fetch` headers; or a browser for texts (Lynx, Links, w3m), which sends none |
| `maybe` | the agent of a browser without those headers: a program that says it is a browser, as most crawlers do, or an old browser; and every browser on a site without HTTPS, where browsers do not send them |
| `bot` | a crawler, a monitor, a scanner, a fetcher of previews that says what it is |
| `ai` | a crawler or an assistant of a language model (GPTBot, ChatGPT-User, ClaudeBot, PerplexityBot, Bytespider ...) |
| `tool` | a program that speaks HTTP: curl, a library, a script |
| `none` | no `User-Agent` at all |
| `old` | an entry from a log of before the journal: not known |

**The views** are texts at addresses of the server: what everybody asked
for, and from where. The page has links to them at its end. Who is shown
them is the setting `TET_WEB_VIEWS`:

* `masked` (the default): everybody. A request that comes from the machine
  of the server itself, and that no proxy passed on, is shown everything.
  Every other request is shown the addresses of the clients cut short: an
  IPv4 address without its last byte (`203.0.113.0`), an IPv6 address by
  its first 48 bits (`2001:db8:1::`), each address of the owner as
  `0.0.0.0`. It is shown a calculation that still runs without its numbers
  (`tet 1500 ...`, `/?...`), since who knows them can stop it
  ([Stopping a calculation](#stopping-a-calculation)), and a page of this
  site that a request came from without its query. Such a view says so in
  its first line (`format=tsv`, a table for programs, has its rows alone),
  and its options choose among what is shown: they find nothing more.
* `open`: everybody, as the machine itself is shown them: whole addresses,
  and the numbers of what runs, with which anybody can stop it.
* `local`: the machine of the server alone. A request that a proxy passed
  on gets the 404 of an address where nothing is.

```console
$ curl -s 'https://hyp4.duckdns.org/log?calcs=1'
# as everybody sees it: the addresses of the clients without their last byte (IPv4) or beyond their first 48 bits (IPv6), the owner's as 0.0.0.0, and without the numbers of the calculations that still run
# 2 entries, the last by time, from 2026-12-02T09:20:08Z to 2026-12-02T09:20:11Z
time                  client       kind   st   took  via     ran  prog  what
2026-12-02T09:20:08Z  203.0.113.0  tool  200  0.002  MISS  0.001  tet   tet 20 2 3 = 16.000000000000000000 0
2026-12-02T09:20:11Z  203.0.113.0  tool  202  3.000  MISS      -  tet   tet 1500 ...: still running after 3 s
$ curl -s 'https://hyp4.duckdns.org/running'
# as everybody sees it: [...]
1 calculation runs, at most 2 at a time; each may take 5 minutes and is stopped then
   running        left  client       calculation
       3 s  4 min 56 s  203.0.113.0  f=tet prec=1500 (its numbers are not shown while it runs)
```

On the machine they are `tet-webctl summary`, `requests`, `users`, `who`,
`running` and `cache` ([Who asks, and for what](#who-asks-and-for-what)),
with everything in them; `GET /views`, or `tet-webctl views`, lists them
all, with every option:

```
The views of tet-web: what everybody asked for, and from where. Who is
shown them is the setting TET_WEB_VIEWS. masked (the default): everybody;
a request that does not come from this machine itself sees the addresses
of the clients cut short (an IPv4 address without its last byte, an IPv6
address by its first 48 bits, the owner's as 0.0.0.0), a calculation that
still runs without its numbers (who knows them can stop it), and a page of
this site that a request came from without its query. open: everybody, as
this machine sees them. local: this machine alone, never through the proxy.

  /summary      the overview: the last hour, day, week, month; by day; what
                sent the requests, with which programs and systems; the
                clients, the calculations and the other sites that lead
                here, each with its first lines
  /log          the requests, one a line: the last 50
  /log?by=F     the requests in groups with their counts. F is one of
                client, net (an IPv6 address by its first 64 bits), day,
                hour (of the day, UTC), program, func (tet, ate, ssrt,
                pen, plog, proot, lzer, lzinv),
                command, agent (the User-Agent), kind, browser (the
                program that the agent names, without its version), os
                (the system that it names), referer, origin, language,
                status, path, outcome, via, proto
  /users        the same as /log?by=net: the clients with the most
                calculations first, with what each of them is; sort= is
                an order of groups here (sort=ran, sort=requests ...)
  /cache        the kept results, one a line; with an option, a table
                with the uses of each entry: sort=hits (found most often),
                longest (took longest to calculate), saved (time times
                hits), size, new, old, used (found last); top=N (50);
                program=tet|sm; min=SECONDS; format=tsv; width=N
  /cache?stats=1  the cache in numbers: what share of the requests it
                answered, what it saved, by program
  /running      the calculations that run now, their age and what is left
                of their time limit
  /views        this text

Which entries (every view of the journal):
  since=T until=T   a date or a time in UTC (2026-11-29, 2026-11-29T14:00),
                    or how long ago (45s, 90m, 24h, 7d)
  program=P         tet, sm or none (pages, files, what was turned away)
  calcs=1           only what has to do with a calculation
  client=A,B        only these clients: whole addresses (203.0.113.7),
                    beginnings of addresses, which end with a . or a :
                    (203.0.113. 2001:db8:1:), networks as the views show
                    them (2001:db8:1:2::/64), or - (nobody's: an end of a
                    calculation whose request is not known)
  not=A,B           not these clients
  own=0             without this machine and the owner's addresses (the
                    setting TET_WEB_OWN); own=only: only those; own=1: all
                    (the overview leaves them out unless it is told own=1;
                    it takes these options and none of the ones below)
  kind=K            browser, maybe (says it is a browser, sends none of
                    the Sec-Fetch headers of one), bot, ai, tool, none (no
                    User-Agent), old (from the log: not known)
  status=S          200, 404, or a class: 4xx, 5xx
  via=V             hit (from the cache), miss (calculated for this
                    request), wait (calculated for an earlier one), done
                    (no request: the end of a calculation), stop (a
                    request to stop a calculation), none
  outcome=O         ok, refused, timeout, busy, failed, running, rejected,
                    stopped (somebody asked to stop it)
  min=SECONDS       only the calculations that ran at least so long
  text=WORDS        only entries that have the text: in the address, the
                    request, the command, the result, the agent, the referer

How they are shown:
  last=N | top=N    how many rows or groups (rows 50, groups 30, days and
                    hours all); all for all of them
  sort=             rows: time (the last ones), longest (the time of the
                    calculation), slowest (the time of the reply), size.
                    Groups: requests, calcs, tet, sm, errors, ran (the
                    seconds that programs ran), longest, clients, browsers,
                    days, first, last, name
  wide=1            rows with the protocol, the Sec-Fetch headers, the
                    language, the referer, the origin and the agent
  brief=1           groups in fewer columns, as the overview has them:
                    without the first entry, and a client without the
                    whole of its agent
  width=N           the most characters of a long column (120; 0: all)
  format=tsv        the fields between tabs, none of them cut, for programs

The columns of a row: the time (UTC); the client; its kind, with a * for
the owner's own; the status; the seconds the reply took; how the request
came to its calculation (via); the seconds the program ran; the program;
and the command with its result, or the request. A row whose via is DONE
is no request: a calculation ended that nobody waited for any more; it has
the client of the request that had started it, and the time that it ran.

The columns of a group: requests; calcs (requests for calculations); tet
and sm of them; hit, the share of them that the cache answered; errors
(what was asked and gave no result: turned away, refused, failed, stopped
at the time limit); ran s, the seconds that programs ran for what the
group started; longest s; clients (different ones, an IPv6 address by its
first 64 bits) and the browsers among them; the days with a request; the
first and the last entry. A client has, in the place of the clients: its
kind, the program and the system that its agent names, its language, the
first other site that it came from, and its agent.

A referer of this site is its path (/?func=tet...), and (this site) where
sites are named: the others are the sites that lead here.

Examples:
  /log?last=100&own=0
  /log?program=sm&calcs=1&last=20&wide=1
  /log?sort=longest&top=20
  /log?by=day&own=0
  /log?by=command&program=tet&since=7d&top=20
  /log?by=referer&own=0
  /users?own=0&top=20&since=24h
  /users?sort=ran
  /cache?sort=hits&top=20
  /cache?sort=longest&program=tet
  /cache?stats=1
```

The examples below are those of a server run by hand, with a limit of 20
seconds, that a few made-up clients asked: a reader of a forum with
Firefox, somebody with two addresses of one IPv6 network who came from a
search, a telephone, a script, an assistant, two crawlers, and the owner
(`TET_WEB_OWN=192.0.2.200`). `web/ctl.sh` asks the server of the address
that `TET_WEB_LOCAL` names; the first command is the overview:

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh summary
tet-web 8de7219+ at 2026-11-30T14:49:17Z, up 43 s
the journal has 19 entries, from 2026-11-30T14:48:50Z to 2026-11-30T14:49:12Z
2 of the entries are of this machine and of the owner's addresses (TET_WEB_OWN): left out, own=1 counts them

                   requests  clients  browsers  calcs  tet  sm  hit  errors   ran s
the last hour            16        7         3     10    7   3  30%       4  21.753
today (UTC)              16        7         3     10    7   3  30%       4  21.753
the last 24 hours        16        7         3     10    7   3  30%       4  21.753
the last 7 days          16        7         3     10    7   3  30%       4  21.753
the last 30 days         16        7         3     10    7   3  30%       4  21.753
all                      16        7         3     10    7   3  30%       4  21.753

== by day, the last 14 (by=day)
day         requests  calcs  tet  sm  hit  errors   ran s  longest s  clients  browsers
2026-11-30        16     10    7   3  30%       4  21.753     20.000        7         3

== what sent the requests (by=kind)
kind     requests  calcs  tet  sm   hit  errors   ran s  longest s  clients  browsers  days
browser        10      7    5   2   14%       3  21.749     20.000        3         3     1
maybe           2      1    0   1    0%       0   0.004      0.004        1         0     1
tool            2      1    1   0  100%       1   0.000      0.000        1         0     1
ai              1      1    1   0  100%       0   0.000      0.000        1         0     1
bot             1      0    0   0     -       0   0.000      0.000        1         0     1

== the browsers and the other programs (by=browser)
browser       requests  calcs  tet  sm   hit  errors   ran s  longest s  clients  browsers  days
Chrome               8      5    2   3   20%       2  20.794     20.000        3         2     1
Firefox              4      3    3   0    0%       1   0.959      0.584        1         1     1
curl                 2      1    1   0  100%       1   0.000      0.000        1         0     1
ChatGPT-User         1      1    1   0  100%       0   0.000      0.000        1         0     1
Googlebot            1      0    0   0     -       0   0.000      0.000        1         0     1

== the systems that they say they run on (by=os)
os       requests  calcs  tet  sm   hit  errors   ran s  longest s  clients  browsers  days
Windows         6      4    1   3    0%       2  20.794     20.000        2         1     1
-               4      2    2   0  100%       1   0.000      0.000        3         0     1
FreeBSD         4      3    3   0    0%       1   0.959      0.584        1         1     1
Android         2      1    1   0  100%       0   0.000      0.000        1         1     1

== the 10 clients with the most calculations (/users)
client             requests  calcs  tet  sm   hit  errors   ran s  days  last                  kind     browser       os       lang   from
2001:db8:1:2::/64         4      3    1   2    0%       2  20.790     1  2026-11-30T14:49:12Z  browser  Chrome        Windows  en-us  https://www.google.com
203.0.113.5               4      3    3   0    0%       1   0.959     1  2026-11-30T14:48:51Z  browser  Firefox       FreeBSD  pl     https://tetrationforum.org
198.51.100.77             2      1    0   1    0%       0   0.004     1  2026-11-30T14:48:55Z  maybe    Chrome        Windows  -      -
198.51.100.9              2      1    1   0  100%       1   0.000     1  2026-11-30T14:48:55Z  tool     curl          -        -      -
203.0.113.80              2      1    1   0  100%       0   0.000     1  2026-11-30T14:48:55Z  browser  Chrome        Android  de-de  -
192.0.2.44                1      1    1   0  100%       0   0.000     1  2026-11-30T14:48:55Z  ai       ChatGPT-User  -        -      -
198.51.100.120            1      0    0   0     -       0   0.000     1  2026-11-30T14:48:55Z  bot      Googlebot     -        -      -

== the 10 calculations asked for most often (by=command&calcs=1)
requests  calcs  tet  sm  hit  errors   ran s  longest s  clients  browsers  days  command
       3      3    3   0  67%       0   0.373      0.373        3         2     1  tet 20 2 0.5
       2      2    2   0  50%       0   0.584      0.584        2         1     1  tet --ate 20 2 65536
       1      1    0   1   0%       0   0.787      0.787        1         1     1  symbolic-math '2^^0.5'
       1      1    0   1   0%       1   0.003      0.003        1         1     1  symbolic-math '3^^^2'
       1      1    0   1   0%       0   0.004      0.004        1         0     1  symbolic-math 'N(pi,40)'
       1      1    1   0   0%       1  20.000     20.000        1         1     1  tet --ssrt 20 650 -0.47
       1      1    1   0   0%       1   0.002      0.002        1         1     1  tet 20 2 6

== the 10 calculations that ran longest (sort=longest)
time                  client                kind      st    took  via      ran  prog  what
2026-11-30T14:49:12Z  2001:db8:1:2:ffff::1  browser  504  20.000  DONE  20.000  tet   tet --ssrt 20 650 -0.47: no result within 20 s, the limit of this ser…
2026-11-30T14:48:52Z  2001:db8:1:2::10      browser  200   0.788  MISS   0.787  sm    symbolic-math '2^^0.5' = 1 line(s), 0 file(s): 1.45878181603642170068…
2026-11-30T14:48:51Z  203.0.113.5           browser  200   0.586  MISS   0.584  tet   tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-30T14:48:51Z  203.0.113.5           browser  200   0.374  MISS   0.373  tet   tet 20 2 0.5 = 1.4587818160364217007 0
2026-11-30T14:48:55Z  198.51.100.77         maybe    200   0.005  MISS   0.004  sm    symbolic-math 'N(pi,40)' = 1 line(s), 0 file(s): 3.141592653589793238…
2026-11-30T14:48:52Z  2001:db8:1:2:ffff::1  browser  200   0.004  MISS   0.003  sm    symbolic-math '3^^^2' = 1 line(s), 0 file(s), with an error: error: e…
2026-11-30T14:48:51Z  203.0.113.5           browser  200   0.002  MISS   0.002  tet   tet 20 2 6: integer tower at height 6: exponential overflow: result e…

== the other sites that requests came from (by=referer)
requests  calcs  tet  sm  hit  errors  ran s  longest s  clients  browsers  days  referer
       1      0    0   0    -       0  0.000      0.000        1         1     1  https://tetrationforum.org
       1      0    0   0    -       0  0.000      0.000        1         1     1  https://www.google.com
```

The requests, the last ones; the last line is the end of a calculation
that ran into the limit after its request had stopped waiting:

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh requests last=6 own=0
# 6 of 17 entries, the last by time, from 2026-11-30T14:48:50Z to 2026-11-30T14:49:12Z
time                  client                kind      st    took  via      ran  prog  what
2026-11-30T14:48:55Z  198.51.100.9          tool     400   0.000  -          -  -     GET /?func=exp rejected: func is tet, ate, slog, sroot, ssrt, pen, plog, proot, lzer or lzinv, not "exp"
2026-11-30T14:48:55Z  192.0.2.44            ai       200   0.000  HIT    0.584  tet   tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-30T14:48:55Z  198.51.100.77         maybe    200   0.000  -          -  -     GET /sm/examples
2026-11-30T14:48:55Z  198.51.100.77         maybe    200   0.005  MISS   0.004  sm    symbolic-math 'N(pi,40)' = 1 line(s), 0 file(s): 3.141592653589793238462643383279502884197
2026-11-30T14:48:55Z  198.51.100.120        bot      200   0.000  -          -  -     GET /robots.txt
2026-11-30T14:49:12Z  2001:db8:1:2:ffff::1  browser  504  20.000  DONE  20.000  tet   tet --ssrt 20 650 -0.47: no result within 20 s, the limit of this server; tet itself has no limit: build it and run the…
```

The longest calculations, what is asked for most often, and the runs of
`symbolic-math` with everything that their senders said:

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh requests sort=longest top=3
# 3 of 22 entries, the calculations that ran longest, from 2026-11-30T14:48:50Z to 2026-11-30T14:49:17Z
time                  client                kind      st    took  via      ran  prog  what
2026-11-30T14:49:12Z  2001:db8:1:2:ffff::1  browser  504  20.000  DONE  20.000  tet   tet --ssrt 20 650 -0.47: no result within 20 s, the limit of this server; tet itself has no limit: build it and run the…
2026-11-30T14:48:52Z  2001:db8:1:2::10      browser  200   0.788  MISS   0.787  sm    symbolic-math '2^^0.5' = 1 line(s), 0 file(s): 1.4587818160364217006839716610386
2026-11-30T14:48:51Z  203.0.113.5           browser  200   0.586  MISS   0.584  tet   tet --ate 20 2 65536 = 4.0000000000000000000 0
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh requests by=command calcs=1 top=4
# 4 of 7 groups by command of 11 entries, from 2026-11-30T14:48:51Z to 2026-11-30T14:49:12Z
requests  calcs  tet  sm  hit  errors  ran s  longest s  clients  browsers  days  first                 last                  command
       3      3    3   0  67%       0  0.373      0.373        3         2     1  2026-11-30T14:48:51Z  2026-11-30T14:48:55Z  tet 20 2 0.5
       2      2    2   0  50%       0  0.584      0.584        2         1     1  2026-11-30T14:48:51Z  2026-11-30T14:48:55Z  tet --ate 20 2 65536
       1      1    0   1   0%       0  0.787      0.787        1         1     1  2026-11-30T14:48:52Z  2026-11-30T14:48:52Z  symbolic-math '2^^0.5'
       1      1    0   1   0%       1  0.003      0.003        1         1     1  2026-11-30T14:48:52Z  2026-11-30T14:48:52Z  symbolic-math '3^^^2'
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh requests program=sm calcs=1 wide=1 width=40
# 3 entries, the last by time, from 2026-11-30T14:48:52Z to 2026-11-30T14:48:55Z
time                  client                kind      st   took  via     ran  prog  bytes  proto            fetch                          language        referer  origin  agent                                                                                                            what
2026-11-30T14:48:52Z  2001:db8:1:2::10      browser  200  0.788  MISS  0.787  sm    21131  HTTP/2.0 tls1.3  same-origin/navigate/document  en-US,en;q=0.9  /sm      -       Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36  symbolic-math '2^^0.5' = 1 line(s), 0 f…
2026-11-30T14:48:52Z  2001:db8:1:2:ffff::1  browser  200  0.004  MISS  0.003  sm    21184  HTTP/2.0 tls1.3  same-origin/navigate/document  en-US,en;q=0.9  /sm      -       Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36  symbolic-math '3^^^2' = 1 line(s), 0 fi…
2026-11-30T14:48:55Z  198.51.100.77         maybe    200  0.005  MISS  0.004  sm    21156  HTTP/2.0 tls1.3  -                              -               -        -       Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36  symbolic-math 'N(pi,40)' = 1 line(s), 0…
```

The clients, and where the requests came from (`(this site)` are the forms
of the page itself):

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh users
# 9 groups by net of 21 entries, from 2026-11-30T14:48:50Z to 2026-11-30T14:49:17Z
client             requests  calcs  tet  sm   hit  errors   ran s  longest s  days  first                 last                  kind     browser       os       lang   from                        agent
2001:db8:1:2::/64         4      3    1   2    0%       2  20.790     20.000     1  2026-11-30T14:48:51Z  2026-11-30T14:49:12Z  browser  Chrome        Windows  en-us  https://www.google.com      Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36
203.0.113.5               4      3    3   0    0%       1   0.959      0.584     1  2026-11-30T14:48:50Z  2026-11-30T14:48:51Z  browser  Firefox       FreeBSD  pl     https://tetrationforum.org  Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0
198.51.100.77             2      1    0   1    0%       0   0.004      0.004     1  2026-11-30T14:48:55Z  2026-11-30T14:48:55Z  maybe    Chrome        Windows  -      -                           Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36
198.51.100.9              2      1    1   0  100%       1   0.000      0.000     1  2026-11-30T14:48:55Z  2026-11-30T14:48:55Z  tool     curl          -        -      -                           curl/8.11.0
203.0.113.80              2      1    1   0  100%       0   0.000      0.000     1  2026-11-30T14:48:55Z  2026-11-30T14:48:55Z  browser  Chrome        Android  de-de  -                           Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36
192.0.2.44                1      1    1   0  100%       0   0.000      0.000     1  2026-11-30T14:48:55Z  2026-11-30T14:48:55Z  ai       ChatGPT-User  -        -      -                           Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; ChatGPT-User/1.0; +https://openai.com/bot
127.0.0.1                 3      0    0   0     -       0   0.000      0.000     1  2026-11-30T14:48:57Z  2026-11-30T14:49:17Z  none     -             -        -      -                           -
192.0.2.200               1      0    0   0     -       0   0.000      0.000     1  2026-11-30T14:48:55Z  2026-11-30T14:48:55Z  browser  Firefox       FreeBSD  pl     -                           Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0
198.51.100.120            1      0    0   0     -       0   0.000      0.000     1  2026-11-30T14:48:55Z  2026-11-30T14:48:55Z  bot      Googlebot     -        -      -                           Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh requests by=referer own=0 brief=1
# 4 groups by referer of 17 entries, from 2026-11-30T14:48:50Z to 2026-11-30T14:49:12Z
requests  calcs  tet  sm  hit  errors   ran s  longest s  clients  browsers  days  referer
       7      7    5   2  14%       3  21.749     20.000        3         3     1  (this site)
       7      3    2   1  67%       1   0.004      0.004        5         1     1  -
       1      0    0   0    -       0   0.000      0.000        1         1     1  https://tetrationforum.org
       1      0    0   0    -       0   0.000      0.000        1         1     1  https://www.google.com
```

A client is a network: an address, or the first 64 bits of an IPv6 address,
as the counter of the page has it, so that the addresses that one machine
gives itself, a new one every day, are one client; `by=client` has each
address by itself. `format=tsv` gives every field of the entries between
tabs, none of them cut, for another program:

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh requests format=tsv last=1 own=0 | tr '\t' '|'
time|client|kind|own|method|status|took|bytes|via|program|outcome|ran|target|command|result|agent|referer|origin|language|fetch|proto|net
2026-11-30T14:49:12Z|2001:db8:1:2:ffff::1|browser|0|DONE|504|20.000|0|DONE|tet|timeout|20.000||tet --ssrt 20 650 -0.47|no result within 20 s, the limit of this server; tet itself has no limit: build it and run the command|Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36|/||en-US,en;q=0.9|same-origin/navigate/document|HTTP/2.0 tls1.3|2001:db8:1:2::/64
```

An option that is none is said, and the status of the reply is 400:

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh requests first=3
error: first is no option of a view: /views lists them
```

**From another machine** the views are at the address of the site
(`https://hyp4.duckdns.org/summary`, `/log?by=day&own=0`, ...), as everybody
is shown them. With everything in them they are read over ssh
(`web/ctl.sh summary` runs `tet-webctl summary` on the machine of the
server), or in a browser through a tunnel of ssh: a request that comes
through the tunnel comes from the machine itself. (So whoever may log in
on the machine may read them whole: they are no more secret there than the
log is to root.)

```console
$ ssh -N -L 8081:127.0.0.1:8080 lgryglicki@ovh &
$ curl -s 'http://127.0.0.1:8081/summary'              # or the same address in a browser
$ curl -s 'http://127.0.0.1:8081/log?by=day&own=0'
```

**The owner's own requests.** `TET_WEB_OWN` in the settings file names the
addresses of the owner; the machine of the server is always one of them.
The overview leaves their requests out, unless it is told `own=1`; the
other views show them, marked with a `*`, unless they are told `own=0`.
`tet-webctl own` shows and sets the setting.

**Naming clients.** `TET_WEB_OWN`, `client=` and `not=` take the same
names, with commas between them. An address is that address alone:
`203.0.113.7` does not name `203.0.113.70`, and it is the same however it
is written. The beginning of addresses ends with a `.` or a `:`:
`203.0.113.` and `2001:db8:1:` name every address that begins so. A
network says its bits: `203.0.113.0/24`, or `2001:db8:1:2::/64`, which is
how the views show the clients of IPv6, so that a client of a table can be
copied into `client=`.

**What was asked before there was a journal.** `tet-web --import-log` reads
the lines of a log of the server on its standard input and writes them as
the lines of a journal: the requests and the ends of calculations, with
their clients, and with the kind `old`, since no log says what sent them.
`web/freebsd/install.sh` does that once, when it finds no journal: the
views of a server that is updated begin with what its log has.

```console
# { bzcat /var/log/tet-web.log.0.bz2; cat /var/log/tet-web.log; } | tet-web --import-log > journal
tet-web: 24847 requests and 15 ends of calculations are now lines of a journal; 50 other lines of the log are none
```

That is the log of hyp4.duckdns.org from 14 to 30 November 2026, as its
update of that day read it: the older part first, then the log itself.

## Running it

```console
$ cargo build --release --bin tet            # the repository root: tet itself
$ cd web/server
$ TET_WEB_TET=../../target/release/tet cargo run --release
2026-11-14T15:11:23Z tet-web listening on 127.0.0.1:8080: tet=../../target/release/tet revision=""; a request waits 2 minutes, a calculation may take 3 hours, 16 at a time, threads of one tet: one, its memory: unlimited, its niceness: that of the server
```

`http://127.0.0.1:8080/` is the page, and `http://127.0.0.1:8080/summary`
says who asked it for what
(`TET_WEB_LOCAL=127.0.0.1:8080 web/ctl.sh summary`). The tests:

```console
$ cd web/server
$ cargo test          # the units, and the server as a process with a script in the place of tet
$ cargo clippy --all-targets -- -D warnings
$ cargo fmt --check
```

## Installing on FreeBSD

`web/freebsd/install.sh` installs or updates everything on the machine it
runs on, as root, from a tree in which `tet` and `tet-web` are built;
`web/deploy.sh [user@host]` builds both on the machine that it runs on
(`tet` as a static program, with `make static`), copies the programs and the
service files to the other machine, runs `install.sh` there and checks the
site from outside; with `BUILD=there` it copies the working tree instead and
builds on that machine. Both can be repeated:
a later run installs the new binaries, restarts the server (its cache
starts empty, and the calculations that run are ended) and leaves what is
already in place as it is: the settings, the counter and the journal.

```console
$ SITE=hyp4.duckdns.org web/deploy.sh    # https://hyp4.duckdns.org only; the name points to the machine
$ web/deploy.sh                          # an update: the site that is installed stays
$ SITE=ip web/deploy.sh                  # plain HTTP on the address of the machine, without a name
```

What is installed:

* `/usr/local/bin/tet`, `/usr/local/bin/tet-web` and
  `/usr/local/bin/tet-webctl` (`web/ctl.sh`);
* `/usr/local/bin/symbolic-math`, when `web/deploy.sh` had a static binary
  of it to copy ([symbolic-math](#symbolic-math));
* the service `tet_web` (`/usr/local/etc/rc.d/tet_web`): the server as the
  user `tetweb` on `127.0.0.1:8080`, kept running by daemon(8), its log in
  `/var/log/tet-web.log` (rotated by newsyslog: ten files of 5 MB);
* `/usr/local/etc/tet-web.conf`, the settings file, only when there is
  none: what was set there stays;
* `/var/db/tet-web/journal`, the journal of the server
  ([The journal and its views](#the-journal-and-its-views)), only when
  there is none: it is made of the log up to then, so that the views have
  what was asked before the server kept a journal;
* the packages `caddy` and `portacl-rc`: Caddy faces the network as the user
  `www` and passes the requests on;
* marked rules in `/etc/pf.conf` when pf is enabled: TCP port 80, and for a
  domain TCP and UDP port 443, for IPv4 and IPv6.

`/etc/rc.conf` and `/etc/pf.conf` are kept as they were in
`/etc/rc.conf.before-tet-web` and `/etc/pf.conf.before-tet-web`.

With a domain name Caddy serves `https://name` only
(`freebsd/Caddyfile.domain`): it obtains the certificate from Let's Encrypt
by itself and renews it by itself, plain HTTP is answered with a redirect
to `https://name` for the name and for the bare address, and the replies
carry `Strict-Transport-Security`. The name has to point to the machine
before that, because the certificate authority checks it there. The contact
address for the certificate authority is `ACME_EMAIL`, or the first line of
`web/acme-email.secret` (a file that is not in the repository); it is
optional, and without it the address that is installed stays.
With `SITE=ip` Caddy serves plain HTTP on every address
(`freebsd/Caddyfile.ip`). In both configurations Caddy tells the server,
in two headers of its own, the protocol and the encryption of each request
(`X-Request-Proto`, `X-Request-Tls`), for the journal. A new configuration
replaces the installed one only when Caddy takes it (`caddy adapt`).

## Administration

Everything below is done on the machine as root with `tet-webctl`, or from
a checkout of the repository on another machine with `web/ctl.sh`, which
runs the same over ssh (on `lgryglicki@ovh`, the machine of
`web/deploy.sh`, unless `user@host` is the last argument).

| Task | Command |
|---|---|
| start | `tet-webctl start` (or `up`) |
| stop | `tet-webctl stop` (or `down`) |
| restart | `tet-webctl restart` |
| what runs, counters, limits, certificate | `tet-webctl status` |
| the longest time of a calculation | `tet-webctl timeout` shows it, `tet-webctl timeout 6h` sets it |
| what was asked for and what was returned | `tet-webctl log`, `tet-webctl log 200`, `tet-webctl log -f` |
| what the cache holds, how its entries are used, its hit ratio | `tet-webctl cache`, `tet-webctl cache sort=hits`, `tet-webctl cache stats` |
| who asks, for what, how often, from where | `tet-webctl summary`, `requests`, `users`, `who` |
| what runs now, and whose it is | `tet-webctl running` |
| the addresses of the owner, which the views can leave out | `tet-webctl own` shows them, `tet-webctl own 203.0.113.7,2001:db8:1:` sets them |
| install a new version | `web/deploy.sh` in the checkout |

### Start, stop, restart, status

`tet-webctl` acts on the server and on the proxy together.

```console
# tet-webctl start           # or up
# tet-webctl stop            # or down: stops both; the calculations that run are ended
# tet-webctl restart         # stop and start: the cache starts empty
# tet-webctl status
```

Both services start by themselves when the machine starts (`tet_web_enable`
and `caddy_enable` in `/etc/rc.conf`). The server is restarted by daemon(8)
if it ever ends by itself. A stop takes two seconds, a start three, a
restart four; `start` returns when the site answers:

```console
$ web/ctl.sh stop
Stopping tet_web.
Waiting for PIDS: 94587.
Stopping caddy... done
tet_web is not running.
caddy is not running.
$ web/ctl.sh start
Starting tet_web.
Starting caddy... done
Log: /var/log/caddy/caddy.log
tet_web is running as pid 95613.
caddy is running as pid 95706.
https://hyp4.duckdns.org/ answers
[...]
```

`status` ends with 0 when the server, the proxy and the site answer:

```console
$ web/ctl.sh status
tet_web is running as pid 91255.
caddy is running as pid 84124.
https://hyp4.duckdns.org/ answers
certificate of hyp4.duckdns.org: valid until Feb 12 13:55:00 2027 GMT; the proxy renews it by itself
tet-web 416b17b+: up 8 min 47 s, requests 195
calculations: 3 running, at most 4 at a time
cache: kept 13 (4502 bytes), hits 24, misses 18, waits 6, dropped 0
limits: a request waits 2 minutes, a calculation may take 3 hours
processes of tetweb:
  PID NI ELAPSED    TIME   RSS COMMAND
91256  0   08:47 0:00.33  5892 /usr/local/bin/tet-web
92337 10   02:09 1:57.19 10676 /usr/local/bin/tet -q 300 2 0.51
92339 10   00:50 0:41.52  8912 /usr/local/bin/tet -q 200 2 0.5
92340 10   00:26 0:19.60  5664 /usr/local/bin/tet -q --ssrt 20 10 0.5
```

The processes are the server and one `tet` for each calculation that runs,
with its time so far. One calculation can be ended alone with `kill` and
its PID; its request is told that `tet` was stopped, and nothing is kept.

Since the server keeps a journal and has a guard, the status has a line
and a process more: where the journal is and how large, and the guard
(`tet-web --guard`), which ends the calculations that are left when the
server is gone ([No calculation outlives its
limit](#no-calculation-outlives-its-limit)). A run of `symbolic-math` is a
process like a `tet`. This is hyp4.duckdns.org a moment after its update of
30 November 2026, with nothing to calculate:

```console
$ web/ctl.sh status
tet_web is running as pid 30894.
caddy is running as pid 96217.
https://hyp4.duckdns.org/ answers
certificate of hyp4.duckdns.org: valid until Feb 12 14:23:42 2027 GMT; the proxy renews it by itself
tet-web 8de7219+: up 44 s, requests 31
counted since 2026-11-23T16:26:17Z: 567 requests to tet from 23 clients, 349 to symbolic-math from 192, 210 clients in all
calculations: 0 running, at most 4 at a time
cache: kept 11 (9020 bytes), hits 1, misses 11, waits 0, dropped 0
limits: a request waits 5 minutes, a calculation may take 6 hours
journal: /var/db/tet-web/journal, 6702 kB (tet-webctl summary)
processes of tetweb:
  PID NI ELAPSED    TIME   RSS COMMAND
30896  0   00:45 0:00.31 24540 /usr/local/bin/tet-web
30904  0   00:45 0:00.00  3424 /usr/local/bin/tet-web --guard
```

The services alone, without `tet-webctl`:

```console
# service tet_web status | start | stop | restart
# service caddy status | start | stop | restart | reload | configtest
```

Caddy waits for the requests that it is passing on before it stops, and a
request may wait two minutes for a calculation: `service caddy stop` alone
can take that long. `tet-webctl stop` stops the server first, with which
those requests end.

### The longest time of a calculation

Six hours as installed (three without a settings file). `tet-webctl
timeout` shows it; with a time it sets it: a number of seconds, or of
minutes, hours or days (`90m`, `6h`, `2d`). Nothing is restarted and nothing
is lost: the server takes the new limit within a few seconds, also for the
calculations that run. Raise it to let one finish; lower it, and the ones
that are beyond it stop. A calculation that runs can be given up to twice
the limit that it started with, which is the processor time that the
kernel allows it ([No calculation outlives its
limit](#no-calculation-outlives-its-limit)); with a limit beyond that, ask
for it again when it has ended: it then starts with the new one.

```console
$ web/ctl.sh timeout
TET_WEB_TIMEOUT=3h
limits: a request waits 2 minutes, a calculation may take 3 hours
$ web/ctl.sh timeout 6h
TET_WEB_TIMEOUT=6h
limits: a request waits 2 minutes, a calculation may take 6 hours
$ web/ctl.sh log 1
2026-11-14T15:08:15Z - SETTINGS a request waits 2 minutes, a calculation may take 6 hours, 4 at a time, threads of one tet: one, its memory: 512 MiB, its niceness: 10
```

The command writes the line `TET_WEB_TIMEOUT=6h` into the settings file
`/usr/local/etc/tet-web.conf`. The file can be edited by hand as well, and
it is where the other limits are changed in the same way, without a
restart: the time a request waits (`TET_WEB_WAIT`), the calculations at a
time (`TET_WEB_JOBS`), and the threads, the memory and the niceness of one
`tet` ([Settings](#settings)). After a change, `tet-webctl status` shows
the limits in use, and `tet-webctl log 1` the line `SETTINGS`, or
`SETTINGS not changed:` with the reason when the file has a mistake.

### The other limits

The server reads `/usr/local/etc/tet-web.conf` on its machine. The file
`web/freebsd/tet-web.conf` of the repository is only what a first
installation puts there: a change of it in a checkout changes nothing on
the machine, and `web/deploy.sh` leaves the file of the machine alone, so
that what was set there survives an update. To change a limit, edit the
file on the machine, or copy one there; nothing is restarted:

```console
# vi /usr/local/etc/tet-web.conf       # on the machine
$ scp web/freebsd/tet-web.conf lgryglicki@ovh:tet-web.conf.new          # or from a checkout
$ ssh lgryglicki@ovh 'sudo install -m 0644 -o root -g wheel tet-web.conf.new /usr/local/etc/tet-web.conf && rm tet-web.conf.new'
$ web/ctl.sh log 1
2026-11-14T16:24:30Z - SETTINGS a request waits 5 minutes, a calculation may take 6 hours, 4 at a time, threads of one tet: 2, its memory: 1024 MiB, its niceness: 10
```

### The cache

```console
# tet-webctl cache                     # every entry, one a line; then the calculations that run
# tet-webctl cache | wc -l             # how many
# tet-webctl cache | grep '^f=ate '    # the super-logarithms
# tet-webctl cache | cut -c 1-200      # long results cut short
```

```console
$ web/ctl.sh cache
f=ate prec=20 base=2 height=4.0000000000000000000 value=65536
f=ssrt prec=20 base=2.0000000000000000000 height=3 value=16
f=tet prec=300 base=2 height=0.51 running=147s
```

[The cache](#the-cache) explains the lines. An empty cache prints nothing
but `the cache is empty`. The cache is in the memory of the server only: a
restart empties it, and nothing else does. It may grow to 1024 MiB
(`tet_web_cache_mb` in `/etc/rc.conf`, read when the server starts);
`tet-webctl status` has its size in the line `cache: kept ...`.

How the entries are used, and what the cache is good for:

```console
# tet-webctl cache stats                    # the hit ratio, what is kept and what it saved, by program
# tet-webctl cache sort=hits top=20         # the 20 entries that were found most often
# tet-webctl cache sort=longest             # the ones that took longest to calculate
# tet-webctl cache sort=saved               # the ones that saved most time: their time, as often as they were found
# tet-webctl cache sort=size program=sm     # the largest runs of symbolic-math (pictures)
# tet-webctl cache sort=used top=10         # the ones that were found last; sort=new, sort=old: by when they were kept
# tet-webctl cache min=60 sort=hits         # only what took a minute or more
```

[The cache](#the-cache) has what these print.

### The log

```console
# tet-webctl log             # the last 20 lines about calculations and about the server itself
# tet-webctl log 200         # the last 200
# tet-webctl log -f          # everything, as it is written; Ctrl-C ends it
```

```console
$ web/ctl.sh log 3
2026-11-14T15:04:35Z 4.1.4.150 GET /?format=html&prec=20&func=ate&numbers=2&base=2&value=65536 -> 200 0.000s HIT 1.721s tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-14T15:04:45Z - DONE tet 300 2 0.51 -> 200 270.574s = 1.46850203312048047550161815289101885815248225760477496374185862244737525454441844516356899578403946...(301 characters) 0
2026-11-14T15:04:59Z 4.1.4.150 GET /?prec=300&func=tet&base=2&height=0.51&format=text -> 200 0.000s HIT 270.574s tet 300 2 0.51 = 1.46850203312048047550161815289101885815248225760477496374185862244737525454441844516356899578403946...(301 characters) 0
```

[The log](#the-log) explains the lines. The file is `/var/log/tet-web.log`;
only root reads it, because it has the addresses of the clients. newsyslog
keeps ten older files of 5 MB each next to it, compressed
(`bzcat /var/log/tet-web.log.0.bz2`). Everything about one function, one
client or one status is a `grep` away:

```console
# grep ' tet --ate ' /var/log/tet-web.log        # every request for a super-logarithm
# grep ' -> 5' /var/log/tet-web.log              # what ended with 500, 503 or 504
# grep -c ' MISS ' /var/log/tet-web.log          # how many calculations were started
```

The log of the proxy, with what it does about the certificate, is
`/var/log/caddy/caddy.log`.

### Who asks, and for what

The server keeps every request with what its sender said of itself
([The journal and its views](#the-journal-and-its-views)) and shows all of
it to its own machine: these commands run there, or over ssh from a checkout
(`web/ctl.sh summary`). Their options are words `name=value`;
`tet-webctl views` lists them all.

```console
# tet-webctl summary                        # the overview: the last hour, day, week, month; by day; what sent
                                            # the requests, with which programs and systems; the clients; the
                                            # calculations; the other sites that lead here
# tet-webctl summary since=7d               # the same of the last week; own=1 with the owner's own requests
# tet-webctl requests                       # the last 50 requests, one a line
# tet-webctl requests last=200 own=0        # the last 200 of the others; last=all for all
# tet-webctl requests program=sm calcs=1    # what was asked of symbolic-math; program=tet: of tet
# tet-webctl requests sort=longest top=20   # the 20 calculations that ran longest
# tet-webctl requests sort=slowest          # the replies that took longest; sort=size: the largest
# tet-webctl requests client=203.0.113.7    # one client; client=203.0.113. or client=2001:db8:1:2::/64: a network
# tet-webctl requests text=zeta wide=1      # what has a text in it, with the agent, the referer, the language
# tet-webctl requests kind=browser since=24h   # the people of the last day
# tet-webctl requests status=5xx            # what ended with 500, 503 or 504; outcome=timeout: at the limit
# tet-webctl requests by=day                # in groups with their counts: day by day
# tet-webctl requests by=hour since=7d      # by the hour of the day (UTC)
# tet-webctl requests by=program            # tet and symbolic-math apart
# tet-webctl requests by=command top=20     # what is asked for most often; by=func: tet, ate, ssrt, pen, lzer ...
# tet-webctl requests by=kind               # browsers, crawlers, assistants, scripts
# tet-webctl requests by=browser            # Firefox, Chrome, curl, Googlebot ...; by=os: Windows, Android ...
# tet-webctl requests by=referer own=0      # the other sites that lead here; by=language: the readers' languages
# tet-webctl requests by=status             # by the status of the reply; by=path: by the page or file
# tet-webctl users                          # the clients, the ones with the most calculations first
# tet-webctl users sort=ran since=24h       # who made the programs run most in the last day
# tet-webctl users sort=requests top=all    # all of them, by their requests; sort=last: who came last
# tet-webctl who 20                         # the 20 clients with the most calculations, with the name of each
                                            # address and the network and the country that it is registered to
# tet-webctl running                        # what runs now, for how long, whose it is, and what is left of its time
# tet-webctl requests format=tsv last=all > requests.tsv    # everything, for another program
```

`who` asks the name service and the registries of addresses (`host`,
`whois`) about each client, which takes a moment for each. These are three
well-known addresses in the place of clients:

```console
$ TET_WEB_LOCAL=127.0.0.1:18080 web/ctl.sh who 3
looking up 3 addresses (a moment for each) ...
client                   requests  calcs  ran s  kind     lang  country  network      registered to                              name
8.8.8.8                  3         3      0.004  tool     -     US       GOGL         Google LLC (GOGL)                          dns.google
2001:41d0:801:2000::/64  2         2      0.742  browser  pl    GB       OVH-PCI-ERI  OVH Ltd                                    -
1.1.1.1                  1         1      0.003  tool     -     AU       APNIC-LABS   APNIC and Cloudflare DNS Resolver project  one.one.one.one
```

`tet-webctl own` names the addresses whose requests the overview leaves
out, and which the other views mark and leave out with `own=0`: those of
the owner. The machine of the server itself is always one of them.

```console
# tet-webctl own                               # shows them
# tet-webctl own 203.0.113.7,2001:db8:1:       # sets them: a whole address, and a beginning of addresses
# tet-webctl own 203.0.113.0/24                # a network
# tet-webctl own none                          # nobody
```

It writes the line `TET_WEB_OWN=...` into the settings file, which the
server reads again without a restart; the last line of what it prints is
what the server says about that in its log.

The journal is `/var/db/tet-web/journal` (and `journal.1`, the part
before it, once it has grown to 64 MiB); only the user of the server reads
it, because it has the addresses of the clients and what they sent. To
begin anew: `tet-webctl stop`, remove both files, `tet-webctl start`.

### Checks

```console
$ curl https://hyp4.duckdns.org/healthz
ok
$ curl https://hyp4.duckdns.org/status
tet-web 416b17b+: up 14 min 52 s, requests 246
calculations: 0 running, at most 4 at a time
cache: kept 26 (209120 bytes), hits 38, misses 28, waits 18, dropped 0
limits: a request waits 2 minutes, a calculation may take 3 hours
$ curl https://hyp4.duckdns.org/stats
{"revision":"416b17b+","uptime_seconds":892,"requests":247,"running":0,"cache":{"entries":26,"bytes":209120,"hits":38,"misses":28,"waits":18,"dropped":0},"limits":{"wait_seconds":120,"timeout_seconds":10800,"jobs":4}}
```

On the machine: who listens (the server on the local port 8080, the proxy
on 80 and 443 for IPv4 and IPv6), and what the packet filter lets in:

```console
$ sockstat -46 -l -P tcp -p 80,443,8080
USER   COMMAND      PID FD PROTO LOCAL ADDRESS         FOREIGN ADDRESS
tetweb tet-web    91256  3 tcp4  127.0.0.1:8080        *:*
www    caddy      84124  5 tcp46 *:443                 *:*
www    caddy      84124 10 tcp46 *:80                  *:*
# pfctl -sr | grep -E 'http|https'
pass in quick on vtnet0 proto tcp from any to (vtnet0) port = http flags S/SA keep state
pass in quick on vtnet0 proto tcp from any to (vtnet0) port = https flags S/SA keep state
pass in quick on vtnet0 proto udp from any to (vtnet0) port = https keep state
$ curl -s http://127.0.0.1:8080/status          # the server itself, without the proxy
$ curl -4 -s https://hyp4.duckdns.org/healthz   # by IPv4
$ curl -6 -s https://hyp4.duckdns.org/healthz   # by IPv6
```

### The certificate

There is nothing to do for it. Caddy obtained the certificate of
`hyp4.duckdns.org` from Let's Encrypt when the site was installed, and
renews it by itself about a month before it ends; a certificate is valid
for 90 days, and no cron job or other program is involved. All it needs is
what the site needs anyway: the name points to the machine, and the ports
80 and 443 are reachable.

`tet-webctl status` has the day until which the certificate is valid. More
about it:

```console
$ echo | openssl s_client -connect hyp4.duckdns.org:443 -servername hyp4.duckdns.org 2>/dev/null | openssl x509 -noout -issuer -subject -dates
issuer=C = US, O = Let's Encrypt, CN = YE1
subject=CN = hyp4.duckdns.org
notBefore=Nov 14 14:23:43 2026 GMT
notAfter=Feb 12 14:23:42 2027 GMT
# grep -E 'certificate obtained|renew|"level":"error"' /var/log/caddy/caddy.log | tail
```

The certificate and its key are in
`/var/db/caddy/data/caddy/certificates/acme-v02.api.letsencrypt.org-directory/hyp4.duckdns.org/`.
Should a new certificate ever be wanted before Caddy renews it: move that
directory away while the service is stopped. Caddy obtains a new one when
it starts. This was tried on 14 November 2026: the new certificate was
there seven seconds after the start. The one above is that one; the status
further up still shows the first one, of 13:55 the same day.

```console
# tet-webctl stop
# mv /var/db/caddy/data/caddy/certificates/acme-v02.api.letsencrypt.org-directory/hyp4.duckdns.org /var/tmp/
# tet-webctl start
# tet-webctl status          # "certificate of hyp4.duckdns.org: valid until" has the new day
# rm -r /var/tmp/hyp4.duckdns.org
```

If no certificate comes (`tet-webctl status`, `/var/log/caddy/caddy.log`),
stop again, move the directory back and start: the old certificate is in
use again. Let's Encrypt issues at most five certificates for one name in
a week, so this is nothing to repeat.

### The name

`hyp4.duckdns.org` is a name of DuckDNS with the two addresses of the
machine. They do not change by themselves. If the machine ever gets other
addresses, the name is set to them with the token of the DuckDNS account
(`web/token.secret` in the checkout, a file that is not in the repository;
`web/email.secret` next to it is the address of that account):

```console
$ curl "https://www.duckdns.org/update?domains=hyp4&token=$(cat web/token.secret)&ip=57.129.175.142&ipv6=2001:41d0:801:2000::1082&verbose=true"
OK
57.129.175.142
2001:41d0:801:2000::1082
NOCHANGE
$ host hyp4.duckdns.org
hyp4.duckdns.org has address 57.129.175.142
hyp4.duckdns.org has IPv6 address 2001:41d0:801:2000::1082
hyp4.duckdns.org mail is handled by 50 hyp4.duckdns.org.
```

For another name, `SITE=the.new.name web/deploy.sh` once it points to the
machine: Caddy obtains the certificate for it.

### Updating

`web/deploy.sh` in the checkout copies the tree, builds on the machine,
installs, restarts the server and checks the site: the page, the API, the
form, and that plain HTTP only redirects. Without `SITE` the site stays as
it is, and so do the settings in `/usr/local/etc/tet-web.conf`, the counter
and the journal. The restart ends the calculations that run and empties
the cache. The checks of the end are also that the views are served to the
network as `TET_WEB_VIEWS` says (with the addresses cut short, as they are,
or not at all), that `tet-webctl summary` has the journal, and that the
guard of the calculations runs.

### When something is wrong

| What is seen | What to do |
|---|---|
| the site does not answer | `tet-webctl status` says which of the two services is down; `tet-webctl start` |
| `all slots are busy calculating; try again later` | `tet-webctl status` lists the calculations that run and their times; wait, end one with `kill` and its PID, or raise `TET_WEB_JOBS` in the settings file |
| `no result within 3 hours, the limit of this server` | `tet-webctl timeout 12h`, then ask the same again: it is calculated again |
| `tet was stopped by the system (signal: ...): it needed more memory than this server allows, or it was ended by hand` | if nobody ended it: raise `TET_WEB_MEMORY_MB` in the settings file (1024 as installed) |
| a setting that was changed is not in use | `tet-webctl log 1`: `SETTINGS not changed:` and the reason |
| the browser warns about the certificate | `tet-webctl status`, then `/var/log/caddy/caddy.log`; the ports 80 and 443 have to be reachable from outside |
| a calculation should stop now | `kill` and its PID from `tet-webctl status` |
| somebody's calculations fill the slots | `tet-webctl running` says whose they are, `tet-webctl users since=24h sort=ran` who made the programs run most |
| a view says `... is no option of a view` | `tet-webctl views` lists the options |

### Files

| File | What it is |
|---|---|
| `/usr/local/etc/tet-web.conf` | the settings that can change while the server runs |
| `/var/log/tet-web.log` | the log of the server |
| `/var/db/tet-web/counter` | the counts of the requests and of their clients (`tet_web_counter` in `/etc/rc.conf`) |
| `/var/db/tet-web/journal`, `journal.1` | the requests, with what their senders said of themselves (`tet_web_journal` in `/etc/rc.conf`) |
| `/usr/local/etc/caddy/Caddyfile` | the site of the proxy: the name, HTTPS, the redirect |
| `/var/log/caddy/caddy.log` | the log of the proxy |
| `/var/db/caddy/` | the certificate and the account at the certificate authority |
| `/usr/local/etc/rc.d/tet_web` | the service; its start settings are `tet_web_*` in `/etc/rc.conf` |
| `/usr/local/bin/tet`, `tet-web`, `tet-webctl` | the programs |
| `/etc/pf.conf` | the packet filter; the lines marked `# tet-web` |

### Removing

`tet-webctl stop`, stop the service `portacl`, delete the three files in
`/usr/local/bin`, the rc script, `/usr/local/etc/tet-web.conf`,
`/usr/local/etc/newsyslog.conf.d/tet-web.conf` and the Caddyfile, remove the
`tet_web_*`, `caddy_*` and `portacl_*` lines from `/etc/rc.conf` and the
lines marked `# tet-web` from `/etc/pf.conf` (`pfctl -f /etc/pf.conf`), then
`pw userdel tetweb` and `pkg delete caddy portacl-rc`; `/var/db/tet-web`
holds the counter and the journal.
