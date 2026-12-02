#!/bin/sh
# Starts, stops and shows the web page and API of tet on the machine where
# web/freebsd/install.sh put them. That script installs this one there as
# tet-webctl:
#
#   tet-webctl start | up      start the server and the proxy in front of it
#   tet-webctl stop | down     stop both; the calculations that run are ended
#   tet-webctl restart         stop and start: the cache starts empty
#   tet-webctl status          what runs, what is being calculated, the
#                              counters, the limits, the certificate
#   tet-webctl log [N]         the last N lines of the log about calculations:
#                              what was asked for and what was returned (20)
#   tet-webctl log -f          the whole log as it is written, until Ctrl-C
#   tet-webctl timeout [TIME]  the longest that one calculation may take:
#                              shows it, or sets it to TIME (seconds, or
#                              90m, 3h, 2d) in the settings file, which the
#                              server reads again without a restart
#   tet-webctl cache           every entry of the cache, one a line, as
#                              f=ate prec=20 base=2 height=4.0000000000000000000 value=65536
#                              from the one used longest ago to the one used
#                              last, then the calculations that run
#   tet-webctl cache stats     the cache in numbers: what share of the
#                              requests it answered, and what it saved
#   tet-webctl cache OPTIONS   its entries as a table, by their use:
#                              sort=hits (found most often), longest (took
#                              longest), saved, size, new, old, used;
#                              top=N program=tet|sm min=SECONDS
#
# Who asks, for what, how often, from where, and how long it takes. The
# server keeps every request with what its sender said of itself (its
# journal), and shows all of it to this machine alone:
#
#   tet-webctl summary [OPTIONS]   the overview: the last hour, day, week
#                              and month; by day; what sent the requests;
#                              the clients, the calculations and the other
#                              sites that lead here. Without the requests of
#                              the owner (see own below) unless own=1
#   tet-webctl requests [OPTIONS]  the requests, one a line: the last 50;
#                              with by=FIELD in groups with their counts
#   tet-webctl users [OPTIONS]     the clients, the ones with the most
#                              calculations first, and what each of them is
#   tet-webctl who [N] [OPTIONS]   the N clients with the most calculations
#                              (15), each with the name of its address and
#                              the network and country it is registered to
#   tet-webctl running         the calculations that run now, whose they
#                              are, and what is left of their time
#   tet-webctl views           every view, and every option
#   tet-webctl own [ADDRESSES] the addresses of the owner, with commas
#                              between them: shows them, or sets them in
#                              the settings file (none for nobody). Each is
#                              a whole address (203.0.113.7), a beginning
#                              of addresses that ends with a . or a :
#                              (203.0.113. 2001:db8:1:), or a network
#                              (2001:db8:1:2::/64)
#
# OPTIONS are words name=value, the ones that `tet-webctl views` lists:
#
#   tet-webctl requests last=100 own=0          the last 100 of the others
#   tet-webctl requests program=sm calcs=1      what was asked of symbolic-math
#   tet-webctl requests sort=longest top=20     the 20 longest calculations
#   tet-webctl requests by=day since=7d         the last week, day by day
#   tet-webctl requests by=command top=20       what is asked for most often
#   tet-webctl requests text=zeta wide=1        with the agent and the referer
#   tet-webctl users sort=ran since=24h         who made the programs run most
#
# It works as root and calls sudo for that. On a machine without the
# service, as in a checkout of the repository, it runs the installed script
# of another machine over ssh:
#
#   web/ctl.sh status [user@host]      the machine of web/deploy.sh by default
#
# A server that somebody runs by hand has its views at the address that
# TET_WEB_LOCAL names:
#
#   TET_WEB_LOCAL=127.0.0.1:8080 web/ctl.sh summary
#
# status ends with 0 when the server, the proxy and the site answer.

set -eu

usage() {
    echo "usage: $0 start|up|stop|down|restart|status|log [N|-f]|timeout [TIME]|own [ADDRESSES]|" >&2
    echo "       cache [stats|OPTIONS]|summary|requests|users|who [N]|running|views [OPTIONS] [user@host]" >&2
    echo "       OPTIONS are words name=value: $0 views lists them" >&2
    exit 2
}
[ $# -ge 1 ] || usage
case "$1" in
    start | up) action=start ;;
    stop | down) action=stop ;;
    restart | status | log | timeout | cache | own) action=$1 ;;
    summary | requests | users | who | running | views) action=$1 ;;
    *) usage ;;
esac
shift
# The views: what the server shows of its journal and of its cache.
case "$action" in
    cache | summary | requests | users | who | running | views) view=yes ;;
    *) view=no ;;
esac

# A text as a part of a query: what is neither a letter nor a digit nor one
# of -._~,:/ as the number of each of its bytes.
encoded() {
    printf '%s' "$1" | od -An -v -tu1 | awk '{
        for (i = 1; i <= NF; i++) {
            c = sprintf("%c", $i)
            if ($i < 128 && c ~ /^[A-Za-z0-9._~,:\/-]$/) printf "%s", c
            else printf "%%%02X", $i
        }
    }'
}

# A word as a shell on another machine reads it as one word.
quoted() {
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

# What the action takes: a number of lines or -f, a time, a number of
# clients, addresses; for a view its options, name=value. One more word is
# the machine.
argument=
query=
host=
for word in "$@"; do
    # (a number of clients is digits, and addresses are made of what
    # addresses are made of: another word is the machine)
    shaped=no
    case "$action:$word" in
        log:-f | log:[0-9]* | timeout:[0-9]* | own:none) shaped=yes ;;
        who:*[!0-9]* | own:*[!0-9a-fA-F.:,/]*) ;;
        who:?* | own:*[.:]*) shaped=yes ;;
    esac
    if [ "$shaped" = yes ]; then
        [ -z "$argument" ] || usage
        argument=$word
        continue
    fi
    case "$view:$action:$word" in
        yes:cache:stats) query="$query${query:+&}stats=1" ;;
        yes:*:*=*)
            name=${word%%=*}
            case "$name" in "" | *[!a-z]*) usage ;; esac
            query="$query${query:+&}$name=$(encoded "${word#*=}")"
            ;;
        *)
            [ -z "$host" ] || usage
            host=$word
            ;;
    esac
done
case "$action:$argument" in
    log:-f | *:) ;;
    log:*[!0-9]*) usage ;;
    timeout:*[!0-9smhd]* | timeout:*[smhd]?*) usage ;;
esac
# The words again without the machine: what the script is run with there.
count=$#
for word in "$@"; do
    if [ -z "$host" ] || [ "$word" != "$host" ]; then set -- "$@" "$word"; fi
done
shift "$count"

# What the server answers at an address of its own, with any status:
# fetch(1) leaves out what a server says about a request that it refuses,
# and that is the reason why an option is none.
asked() {
    at=${listen%:*}
    at=${at#[}
    printf 'GET %s HTTP/1.0\r\nHost: %s\r\n\r\n' "$1" "$listen" | nc -w 120 "${at%]}" "${listen##*:}" |
        awk 'NR == 1 { status = $2 } body { print; next } /^\r?$/ { body = 1 }
            END { exit(status == 200 ? 0 : 1) }'
}

# A view: the text that the server has at a path, with the options. What
# the server says about an option that is none goes where errors go.
shown() {
    if text=$(asked "$1${query:+?$query}"); then
        printf '%s\n' "$text"
    elif [ -n "$text" ]; then
        printf '%s\n' "$text" >&2
        return 1
    else
        echo "$0: tet-web does not answer on $listen, or is one from before the views" >&2
        return 1
    fi
}

# The name that an address has, where it has one. Whoever holds the
# address gives it that name: only what a name is made of is shown.
named() {
    found=$(host -W 3 "$1" 2> /dev/null | awk '/domain name pointer/ { print $NF; exit }' |
        tr -cd 'A-Za-z0-9._-')
    found=${found%.}
    echo "${found:--}"
}

# The country, the network and the holder that an address is registered
# to, between tabs: of the last network that the registries name, which is
# the one of the address itself. The holder wrote those words: what is no
# plain character of them is shown as a question mark.
registered() {
    timeout 20 whois "$1" 2> /dev/null | LC_ALL=C awk '
        function value(text) { sub(/^[^:]*:[ \t]*/, "", text); return text }
        { gsub(/[^ -~]/, "?"); field = tolower($1) }
        field ~ /^(inetnum|inet6num|netrange):$/ { country = net = holder = "" }
        field == "country:" && country == "" { country = toupper(value($0)) }
        field == "netname:" && net == "" { net = value($0) }
        field ~ /^(descr|orgname|org-name|organization|owner):$/ && holder == "" { holder = value($0) }
        END {
            if (country == "") country = "-"
            if (net == "") net = "-"
            if (holder == "") holder = "-"
            printf "%s\t%s\t%s\n", country, net, holder
        }'
}

# The clients with the most calculations and what the network says of each.
who() {
    tab=$(printf '\t')
    case "&$query" in *"&own="*) ;; *) query="own=0${query:+&$query}" ;; esac
    case "&$query" in *"&top="* | *"&last="*) ;; *) query="top=${argument:-15}&$query" ;; esac
    list=$(mktemp)
    trap 'rm -f "$list"' EXIT
    asked "/users?format=tsv&$query" > "$list" || {
        if [ -s "$list" ]; then cat "$list" >&2; else echo "$0: tet-web does not answer on $listen" >&2; fi
        return 1
    }
    echo "looking up $(($(wc -l < "$list") - 1)) addresses (a moment for each) ..." >&2
    {
        printf 'client\trequests\tcalcs\tran s\tkind\tlang\tcountry\tnetwork\tregistered to\tname\n'
        awk -F '\t' '
            NR == 1 { for (i = 1; i <= NF; i++) at[$i] = i; next }
            {
                print $1 "\t" $at["requests"] "\t" $at["calcs"] "\t" $at["ran s"] "\t" \
                    $at["kind"] "\t" $at["lang"]
            }' "$list" |
            while IFS="$tab" read -r client requests calcs ran kind lang; do
                # (a network of IPv6 by one address of it)
                address=${client%/64}
                printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$client" "$requests" "$calcs" "$ran" \
                    "$kind" "$lang" "$(registered "$address")" "$(named "$address")"
            done
    } | column -t -s "$tab"
}

# The views of a server that somebody runs by hand, at the address named.
if [ -n "${TET_WEB_LOCAL:-}" ]; then
    [ "$view" = yes ] && [ -z "$host" ] || {
        echo "$0: TET_WEB_LOCAL is for the views of a server on this machine" >&2
        exit 2
    }
    listen=$TET_WEB_LOCAL
    case "$action" in
        summary | users | running | views | cache) shown "/$action" ;;
        requests) shown /log ;;
        who) who ;;
    esac
    exit
fi

if [ -n "$host" ] || [ ! -x /usr/local/etc/rc.d/tet_web ]; then
    # A terminal there, so that Ctrl-C ends what follows the log.
    terminal=
    if [ "$argument" = -f ] && [ -t 0 ]; then terminal=-t; fi
    words=
    for word in "$@"; do
        words="$words $(quoted "$word")"
    done
    exec ssh $terminal "${host:-lgryglicki@ovh}" "sudo /usr/local/bin/tet-webctl $action$words"
fi
if [ "$(id -u)" != 0 ]; then
    command -v sudo > /dev/null || { echo "$0: run it as root" >&2; exit 1; }
    exec sudo "$0" "$action" "$@"
fi

setting() {
    found=$(sysrc -qn "$1" 2> /dev/null || true)
    echo "${found:-$2}"
}
listen=$(setting tet_web_listen 127.0.0.1:8080)
user=$(setting tet_web_runas tetweb)
log=$(setting tet_web_log /var/log/tet-web.log)
config=$(setting tet_web_config /usr/local/etc/tet-web.conf)
journal=$(setting tet_web_journal /var/db/tet-web/journal)

runs() { service "$1" status > /dev/null 2>&1; }
answers() { [ "$(fetch -q -T 5 -o - "$1/healthz" 2> /dev/null)" = ok ]; }

# The address at which the proxy serves the site: the name of the first
# site in its configuration, or the address of this machine for a port.
site() {
    label=$(awk '/^[^#[:space:]].*\{$/ { print $1; exit }' /usr/local/etc/caddy/Caddyfile 2> /dev/null || true)
    case "$label" in
        "") ;;
        :*)
            interface=$(route -n get default 2> /dev/null | awk '/interface:/ { print $2 }')
            address=$(ifconfig "${interface:-lo0}" 2> /dev/null | awk '$1 == "inet" { print $2; exit }')
            [ "$label" = :80 ] && label=
            echo "http://${address:-127.0.0.1}$label"
            ;;
        *) echo "https://$label" ;;
    esac
}

# Until when the certificate is valid that the proxy serves for a name.
certificate() {
    end=$(openssl s_client -connect 127.0.0.1:443 -servername "$1" < /dev/null 2> /dev/null |
        openssl x509 -noout -enddate 2> /dev/null | sed 's/^notAfter=//')
    if [ -n "$end" ]; then
        echo "certificate of $1: valid until $end; the proxy renews it by itself"
    else
        echo "certificate of $1: the proxy serves none"
        return 1
    fi
}

start() {
    runs tet_web || service tet_web start
    for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
        answers "http://$listen" && break
        sleep 0.5
    done
    runs caddy || service caddy start
    # The proxy answers once it has its certificate, which it may have to
    # obtain first.
    url=$(site)
    for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
        [ -n "$url" ] || break
        answers "$url" && break
        sleep 1
    done
}

stop() {
    # The server first. The proxy waits for the requests that it is passing
    # on before it stops, and a request may wait minutes for a calculation:
    # those end with the server.
    if runs tet_web; then service tet_web stop || true; fi
    if runs caddy; then service caddy stop || true; fi
    # The calculations end with the server: its guard sees to that, and
    # takes a moment. Whatever runs as its user after that was left by a
    # server that did not end them, and is ended here.
    for attempt in 1 2 3 4 5 6; do
        [ -n "$(pgrep -u "$user" || true)" ] || break
        sleep 0.5
    done
    for pid in $(pgrep -u "$user" || true); do
        kill "$pid" 2> /dev/null || true
    done
}

# The states of the two services; fails when one of them does not run.
services() {
    both=0
    for name in tet_web caddy; do
        service "$name" status 2>&1 || both=1
    done
    return "$both"
}

status() {
    fine=0
    services || fine=1
    url=$(site)
    if [ -n "$url" ] && answers "$url"; then
        echo "$url/ answers"
    else
        echo "${url:-the site of the proxy} does not answer"
        fine=1
    fi
    case "$url" in
        https://*) certificate "${url#https://}" || fine=1 ;;
    esac
    fetch -q -T 5 -o - "http://$listen/status" 2> /dev/null || {
        echo "tet-web does not answer on $listen"
        fine=1
    }
    if [ -e "$journal" ]; then
        echo "journal: $journal, $(($(wc -c < "$journal") / 1024)) kB (tet-webctl summary)"
    else
        echo "journal: none in a file: the views begin anew with every start"
    fi
    echo "processes of $user:"
    ps -ww -U "$user" -o pid,nice,etime,time,rss,command || true
    return "$fine"
}

# The lines of the log that say what was asked for and what was returned,
# and those about the server itself: its starts and its settings.
calculations() {
    if [ "$argument" = -f ]; then
        exec tail -F "$log"
    fi
    grep -E ' (MISS|HIT|WAIT) | - DONE | - SETTINGS | rejected: | tet-web listening on ' "$log" |
        tail -n "${argument:-20}"
}

# Shows the longest that a calculation may take, after setting it.
limit() {
    if [ -n "$argument" ]; then
        if [ "${argument%[smhd]}" -lt 1 ]; then
            echo "$0: the time is at least 1 second" >&2
            exit 2
        fi
        if grep -q '^[[:space:]]*TET_WEB_TIMEOUT[[:space:]]*=' "$config" 2> /dev/null; then
            sed -i '' -e "s/^[[:space:]]*TET_WEB_TIMEOUT[[:space:]]*=.*/TET_WEB_TIMEOUT=$argument/" "$config"
        else
            echo "TET_WEB_TIMEOUT=$argument" >> "$config"
        fi
        # The server looks at the file every two seconds.
        sleep 3
    fi
    grep '^[[:space:]]*TET_WEB_TIMEOUT[[:space:]]*=' "$config" 2> /dev/null ||
        echo "$config does not set TET_WEB_TIMEOUT: 3 hours"
    fetch -q -T 5 -o - "http://$listen/status" 2> /dev/null | grep '^limits: ' || {
        echo "tet-web does not answer on $listen"
        return 1
    }
}

# The entries of the cache. The server lists them for a request from this
# machine only, and for none that the proxy passes on.
entries() {
    answers "http://$listen" || {
        echo "tet-web does not answer on $listen" >&2
        return 1
    }
    if [ -n "$query" ]; then
        shown /cache
        return
    fi
    # grep passes every line on and tells whether there was one.
    fetch -q -T 60 -o - "http://$listen/cache" 2> /dev/null | grep '' ||
        echo "the cache is empty" >&2
}

# Shows the addresses of the owner, after setting them: the views can leave
# the requests of these out.
mine() {
    if [ -n "$argument" ]; then
        addresses=$argument
        [ "$addresses" != none ] || addresses=
        if grep -q '^[[:space:]]*TET_WEB_OWN[[:space:]]*=' "$config" 2> /dev/null; then
            # (a network has a / in it)
            sed -i '' -e "s|^[[:space:]]*TET_WEB_OWN[[:space:]]*=.*|TET_WEB_OWN=$addresses|" "$config"
        else
            echo "TET_WEB_OWN=$addresses" >> "$config"
        fi
        # The server looks at the file every two seconds, and says in its
        # log what it read.
        sleep 3
    fi
    grep '^[[:space:]]*TET_WEB_OWN[[:space:]]*=' "$config" 2> /dev/null ||
        echo "$config does not set TET_WEB_OWN: nobody is named"
    grep ' - SETTINGS ' "$log" | tail -n 1
}

case "$action" in
    start)
        start
        status
        ;;
    stop)
        stop
        # Stopped is what was asked for.
        services || true
        ;;
    restart)
        stop
        start
        status
        ;;
    status) status ;;
    log) calculations ;;
    timeout) limit ;;
    cache) entries ;;
    own) mine ;;
    summary | users | running | views) shown "/$action" ;;
    requests) shown /log ;;
    who) who ;;
esac
