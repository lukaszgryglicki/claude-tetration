#!/bin/sh
# Installs or updates the web page and HTTP API of tet on this FreeBSD
# machine. Run as root from a tree that has the programs in bin/ (tet,
# tet-web and, for the second half of the page, symbolic-math: web/deploy.sh
# copies them there), or in which tet and tet-web are built:
#
#   sudo env SITE=hyp4.duckdns.org sh web/freebsd/install.sh   https://hyp4.duckdns.org only
#   sudo env SITE=ip sh web/freebsd/install.sh                 plain HTTP on every address
#   sudo sh web/freebsd/install.sh                             an update: the site stays
#
# SITE         the domain name that points to this machine, or ip. Without
#              it the site that is installed stays; ip when there is none
# REVISION     text that the page and /stats show as the version
# ACME_EMAIL   contact address for the certificate authority (optional;
#              without it the one that is installed stays)
#
# What it changes, each step only when needed:
#   packages caddy and portacl-rc; the user tetweb;
#   /usr/local/bin/tet, /usr/local/bin/tet-web, /usr/local/bin/tet-webctl,
#   /usr/local/bin/symbolic-math when the tree has bin/symbolic-math, the
#   static binary that web/deploy.sh copies there;
#   /usr/local/etc/rc.d/tet_web, /usr/local/etc/newsyslog.conf.d/tet-web.conf,
#   /usr/local/etc/caddy/Caddyfile;
#   /usr/local/etc/tet-web.conf, the settings of the server: only when there
#   is none, so that what was set there stays;
#   /var/db/tet-web/journal, the requests that the views of the server show
#   (tet-webctl summary): only when there is none, from the log up to now,
#   so that the views have what was asked before the server kept a journal;
#   /etc/rc.conf: tet_web_*, caddy_*, portacl_*;
#   /etc/pf.conf: the lines marked "# tet-web" (ports 80, and 443 for a
#   domain).
# Both files are kept as they were in /etc/rc.conf.before-tet-web and
# /etc/pf.conf.before-tet-web.

set -eu

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
caddyfile=/usr/local/etc/caddy/Caddyfile
settings=/usr/local/etc/tet-web.conf
revision=${REVISION:-}
email=${ACME_EMAIL:-}

say() { printf '== %s\n' "$*"; }
fail() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = FreeBSD ] || fail "this script is for FreeBSD"
[ "$(id -u)" = 0 ] || fail "run it as root (sudo)"
# The programs that were copied here; else the ones that were built here:
# the static tet of `make static`, or the release one.
tet="$root/target/release/tet"
for found in "$root"/target/*-freebsd/release/tet "$root/bin/tet"; do
    if [ -x "$found" ]; then tet=$found; fi
done
web="$root/web/server/target/release/tet-web"
if [ -x "$root/bin/tet-web" ]; then web="$root/bin/tet-web"; fi
[ -x "$tet" ] || fail "$tet is missing: make static (or cargo build --release --locked --bin tet)"
[ -x "$web" ] || fail "$web is missing: cargo build --release in web/server"

# An update without SITE must not take https away: the site that this
# script installed before stays, and so does its contact address.
installed=$(sed -n 's|^# tet-web behind Caddy at https://\([a-z0-9.-]*\) only\.$|\1|p' "$caddyfile" 2>/dev/null | head -1)
site=${SITE:-${installed:-ip}}
if [ -z "$email" ] && [ "$site" = "$installed" ]; then
    email=$(awk '$1 == "email" { print $2; exit }' "$caddyfile" 2>/dev/null || true)
fi
case "$site" in
    ip) ;;
    "" | .* | *. | *[!a-z0-9.-]*) fail "SITE is ip or a domain name in lower case, not '$site'" ;;
    *.*) ;;
    *) fail "SITE is ip or a domain name, not '$site'" ;;
esac
case "$revision$email" in *[!A-Za-z0-9.@_+-]*) fail "REVISION and ACME_EMAIL have no spaces or quotes" ;; esac

# The system files that are edited below, as they were before the first run.
[ -e /etc/rc.conf.before-tet-web ] || cp -p /etc/rc.conf /etc/rc.conf.before-tet-web

for package in caddy portacl-rc; do
    if ! pkg info -e "$package"; then
        say "installing the package $package"
        env ASSUME_ALWAYS_YES=yes pkg install -y "$package"
    fi
done

if ! pw usershow tetweb >/dev/null 2>&1; then
    say "creating the user tetweb"
    pw useradd tetweb -c "tet web page and API" -d /nonexistent -s /usr/sbin/nologin
fi

# The counts of the requests and of their clients outlive a restart here,
# and so do the requests themselves: the journal of the server.
install -d -m 0755 -o tetweb -g tetweb /var/db/tet-web
if sysrc -qn tet_web_journal >/dev/null 2>&1; then
    journal=$(sysrc -qn tet_web_journal)
else
    journal=/var/db/tet-web/journal
fi
log=$(sysrc -qn tet_web_log 2>/dev/null || true)
log=${log:-/var/log/tet-web.log}

say "installing tet, tet-web and the service files"
install -m 0755 -o root -g wheel "$tet" /usr/local/bin/tet
install -m 0755 -o root -g wheel "$web" /usr/local/bin/tet-web
install -m 0755 -o root -g wheel "$root/web/ctl.sh" /usr/local/bin/tet-webctl
if [ -x "$root/bin/symbolic-math" ]; then
    say "installing symbolic-math"
    "$root/bin/symbolic-math" --version >/dev/null || fail "$root/bin/symbolic-math does not run here"
    install -m 0755 -o root -g wheel "$root/bin/symbolic-math" /usr/local/bin/symbolic-math
fi
install -m 0555 -o root -g wheel "$here/tet_web" /usr/local/etc/rc.d/tet_web
install -d -m 0755 /usr/local/etc/newsyslog.conf.d
install -m 0644 -o root -g wheel "$here/newsyslog.conf" /usr/local/etc/newsyslog.conf.d/tet-web.conf
if [ -e "$settings" ]; then
    say "keeping the settings in $settings"
else
    say "writing the settings to $settings"
    install -m 0644 -o root -g wheel "$here/tet-web.conf" "$settings"
fi
sysrc tet_web_enable=YES tet_web_revision="$revision" >/dev/null

say "stopping tet-web"
service tet_web stop >/dev/null 2>&1 || true
# The calculations end with the server: its guard sees to that, and takes
# a moment. Whatever runs as its user after that was left by a server of
# before that did not end them, and is ended here.
for attempt in $(jot 6); do
    [ -n "$(pgrep -u tetweb || true)" ] || break
    sleep 0.5
done
left=$(pgrep -u tetweb || true)
if [ -n "$left" ]; then
    say "ending what the server left running:" $left
    kill $left 2>/dev/null || true
    sleep 2
    for pid in $(pgrep -u tetweb || true); do
        kill -KILL "$pid" 2>/dev/null || true
    done
fi

# The log up to now becomes the journal, once: the views of the server then
# have what was asked before it kept one. Who asked is in a log; what the
# senders said of themselves is not. The parts of the log are read from
# the oldest one: tet-web.log.9.bz2 ... tet-web.log.0.bz2, and the log.
# Root reads the log, which is root's alone, and the user of the server
# writes the journal: root makes no file in a directory that is that
# user's, where a name can be made to lead anywhere.
case "$journal" in
    "" | *[!A-Za-z0-9/._-]*) importable=no ;;
    /*) importable=yes ;;
    *) importable=no ;;
esac
if [ "$importable" = yes ] && [ ! -e "$journal" ] && [ -e "$log" ]; then
    say "the log up to now becomes the journal $journal"
    parts=$(ls "$log".* 2>/dev/null |
        sed -n 's|^.*\.\([0-9][0-9]*\)\(\.bz2\)\{0,1\}$|\1 &|p' | sort -rn | cut -d' ' -f2-)
    if for part in $parts "$log"; do
        case "$part" in
            *.bz2) bzcat "$part" ;;
            *) cat "$part" ;;
        esac
    done | su -m tetweb -c "sh -c 'cd / && umask 077 && /usr/local/bin/tet-web --import-log > \"\$1.new\" && mv \"\$1.new\" \"\$1\"' import '$journal'"; then
        :
    else
        # (the server is not kept from starting by its history)
        say "the log could not be read as a journal: the views begin now"
        su -m tetweb -c "rm -f '$journal.new'" || true
    fi
fi

say "starting tet-web"
service tet_web start
ready=no
for attempt in $(jot 20); do
    if [ "$(fetch -q -o - http://127.0.0.1:8080/healthz 2>/dev/null)" = ok ]; then
        ready=yes
        break
    fi
    sleep 0.5
done
[ "$ready" = yes ] || fail "tet-web does not answer on 127.0.0.1:8080; see /var/log/tet-web.log"

# Caddy runs as www; mac_portacl lets that user bind the ports of the web.
say "letting the user www bind the ports 80 and 443"
sysrc portacl_users+=www >/dev/null
sysrc portacl_user_www_tcp="http https" portacl_user_www_udp="https" portacl_enable=YES >/dev/null
service portacl start

wanted=$(mktemp)
trap 'rm -f "$wanted" "${rules:-}"' EXIT
if [ "$site" = ip ]; then
    cat "$here/Caddyfile.ip" > "$wanted"
else
    {
        [ -z "$email" ] || printf '{\n\temail %s\n}\n\n' "$email"
        sed -e "s/@SITE@/$site/g" "$here/Caddyfile.domain"
    } > "$wanted"
fi
if [ -e "$caddyfile" ] && ! cmp -s "$caddyfile" "$caddyfile.sample" &&
    ! grep -q "tet-web behind Caddy" "$caddyfile"; then
    fail "$caddyfile is somebody else's configuration; add the site of $here by hand"
fi
if ! cmp -s "$wanted" "$caddyfile"; then
    # A file that the proxy does not take as its configuration is not put
    # in the place of one that it does.
    if ! refused=$(caddy adapt --config "$wanted" --adapter caddyfile 2>&1 >/dev/null); then
        fail "caddy does not take the new configuration, and $caddyfile stays: $refused"
    fi
    say "writing $caddyfile for the site $site"
    # Caddy, as www, reads it; nobody else has to.
    install -m 0640 -o root -g www "$wanted" "$caddyfile"
fi
sysrc caddy_enable=YES caddy_user=www caddy_group=www >/dev/null

# The packet filter: the rules for the web, marked, after the rules that
# are there. They are in place before Caddy asks for a certificate, which
# the certificate authority checks from outside.
interface=$(route -n get default 2>/dev/null | awk '/interface:/ { print $2 }')
if [ -r /etc/pf.conf ] && [ -n "$interface" ] && pfctl -s info 2>/dev/null | grep -q "Status: Enabled"; then
    rules=$(mktemp)
    grep -v "# tet-web" /etc/pf.conf > "$rules" || true
    if [ "$site" = ip ]; then
        echo "pass in quick on $interface proto tcp from any to ($interface) port 80 keep state # tet-web" >> "$rules"
    else
        echo "pass in quick on $interface proto tcp from any to ($interface) port { 80 443 } keep state # tet-web" >> "$rules"
        echo "pass in quick on $interface proto udp from any to ($interface) port 443 keep state # tet-web" >> "$rules"
    fi
    if ! cmp -s "$rules" /etc/pf.conf; then
        say "opening the web ports on $interface in /etc/pf.conf"
        pfctl -nf "$rules" || fail "the new packet filter rules do not parse; /etc/pf.conf is unchanged"
        [ -e /etc/pf.conf.before-tet-web ] || install -m 0600 -o root -g wheel /etc/pf.conf /etc/pf.conf.before-tet-web
        install -m 0600 -o root -g wheel "$rules" /etc/pf.conf
        pfctl -f /etc/pf.conf
    fi
else
    say "no enabled pf with /etc/pf.conf here: the packet filter is left alone"
fi

if service caddy status >/dev/null 2>&1; then
    say "reloading caddy"
    service caddy reload
else
    say "starting caddy"
    service caddy start
fi

address=$(ifconfig "${interface:-lo0}" 2>/dev/null | awk '$1 == "inet" { print $2; exit }')
if [ "$site" = ip ]; then
    url="http://${address:-127.0.0.1}/"
    [ "$(fetch -q -o - http://127.0.0.1/healthz 2>/dev/null)" = ok ] ||
        fail "caddy does not pass http://127.0.0.1/healthz on to tet-web; see /var/log/caddy/caddy.log"
else
    url="https://$site/"
    say "waiting until $url answers (a first certificate takes a moment)"
    ready=no
    for attempt in $(jot 90); do
        if [ "$(fetch -q -T 5 -o - "${url}healthz" 2>/dev/null)" = ok ]; then
            ready=yes
            break
        fi
        sleep 2
    done
    [ "$ready" = yes ] || fail "${url}healthz does not answer; see /var/log/caddy/caddy.log"
fi
say "done: $url"
