# Changelog

## Next releases — Apache 2.0

- **License change:** AIWAF moves from the Elastic License 2.0 to the Apache License, Version
  2.0 for every package's next release: Python after 1.3.9, Node.js after 1.4.0, Java 1.4.3,
  Rust/Python after 0.2.21 and WASM after 0.2.16. Apache 2.0 allows commercial use, including
  hosted services, adds an express patent grant, and grants no rights to the AIWAF name.
  Published releases keep their terms. Retained MIT contributions and the IPinfo Lite data keep
  theirs (see NOTICE). Package metadata, the Maven POM, the Rust crates and the WASM packaging
  now declare `Apache-2.0`.

## Python 1.4.3 / aiwaf-rust 0.2.25 / WASM 0.2.20 — published; WASM 0.2.21 / Node.js 1.4.4 — prepared

- **Release note:** tag `wasm-v0.2.21` first. Once `aiwaf-wasm` 0.2.21 is on npm, raise the minimum in
  `js/package.json` to `^0.2.21` and update the lockfile, then tag `js-v1.4.4`. Python, Java and PHP
  don't change.
- **Security fix: Node.js native mode checks bodies as Python and regular mode do.** It had a check of its
  own that read a plus sign as a space, so some attacks holding one weren't refused in a JSON body, a form
  or a query. It now uses the shared check, which also stops some false alarms on raw JSON text. Needs
  aiwaf-wasm 0.2.21.
- **Security fix: Node.js native mode counts IPv6 rate limits by /64 network,** as Python, regular mode and
  the shared Redis counter do. Each address had a count of its own, so a client could use a new one for every
  request. Needs aiwaf-wasm 0.2.21.
- **Behavior change in Node.js native mode: an injection no longer blocklists the address.** Only that request
  is refused, as in Python and regular mode, so a false alarm doesn't lock anyone out for a day. The same goes for
  inputs that don't fit a route's saved ones. Keywords, floods and the other checks still blocklist.
- **The Python and Node.js engines share one request pipeline in Rust.** Each had its own copy of the order of the
  checks and of the rules for payload findings, route schemas, countries, rate limits, form timing, crawlers,
  headers and exempt paths. They're now in `aiwaf_core::pipeline`, so a fix reaches both. What is blocked doesn't
  change. aiwaf-wasm has it from 0.2.21, and Python will from the next aiwaf-rust release.
- **Multipart forms are read in Rust.** Python and Node.js each had their own copy of the code that
  finds a form's parts as an upload streams past, and of the rules for its boundary and for which parts
  are files. Both now use one in the engine, so they can't come to disagree. In a local test, checking a
  form with 20 text fields took about 40% less time, and a 1 MB upload about 35% less in Python and
  20% less in Node.js.
- **A file name made only of non-ASCII spaces doesn't make a part a file.** Its content is checked as a
  text field, as it already was for an empty name.
- **Python now requires `aiwaf-rust>=0.2.25`,** and Node.js needs `aiwaf-wasm` 0.2.21. With an older engine,
  the request checks stop with a message that says what to install.
- **Behavior change in Node.js: exempting `/` exempts only the home page,** as in Python. It turned AIWAF
  off for the whole site, in regular and native mode, from `AIWAF_EXEMPT_PATHS`, `exempt_paths` or a stored
  path exemption. If you used it to switch AIWAF off, remove the middleware instead.
- **Regular mode is faster in Flask and Django.** Each protection built the path rules from the manifest
  again on every request; they're now kept until the manifest file or the settings change. Flask also works
  out the client's address once per request. In a local test with a 100-route manifest, a Flask request took
  1.7 ms instead of 14, and Django's path rule lookups 0.1 ms instead of 8. Without a manifest, a Flask
  request took about 30% less time. Native mode already read the manifest once.
- **The Python `rust` extra is removed.** `pip install aiwaf` has installed `aiwaf-rust` since 1.3.0. An old
  `aiwaf[rust]` requirement still installs both, but pip warns that the extra doesn't exist.

## Python 1.4.2 / aiwaf-rust 0.2.24 / WASM 0.2.19 — published; Node.js 1.4.3 / Java 1.4.3 — prepared

- **Release note:** tag `rust-v0.2.24` and `wasm-v0.2.19` first, then `python-v1.4.2`, `js-v1.4.3` and `java-v1.4.3`.
  Java 1.4.3 also carries the changes of the next section.
- **Node.js 1.4.2 on npm has none of the changes in this section.** It was built from the code of the
  next section, so update to 1.4.3. That also requires `aiwaf-wasm` 0.2.19, which has the engine's fixes.
- **Python now requires `aiwaf-rust>=0.2.24`,** so upgrading `aiwaf` also brings the engine's fixes below.
- **Fix: a list of empty settings is no longer taken for SQL.** Text that starts with a number and joins
  empty `NAME=` entries with `||` got a 403. No SQL dialect accepts an `=` followed straight by `||`.
- **Security (Java): blank lines can't tie up a thread.** A body of nothing but line breaks took over a
  second to check at 4 KB and over four at 8 KB. Repeated comment openings and repeated `() {` were
  slow too. All three now take linear time. Java 1.4.0 to 1.4.2 are affected, so update them.
- **Security (Python, Node.js): number-like JSON text can't tie up a worker.** A 64 KB body repeating
  `[-` took about a second to check, which in Node.js held up every other request. It now takes linear
  time. aiwaf-rust 0.2.23, WASM 0.2.18 and earlier are affected, so update them.
- **Security: form fields and values that parsers read differently.** Java now refuses a text field sent
  as base64 or quoted-printable with 413, as the other packages already did, and reads a field's real name
  when another parameter holds a false one in quotes. Node.js and Python refuse a form with a field name
  that parsers such as formidable read differently. A part with an empty file name, or one that only some
  frameworks see, is now checked as text too in Node.js and Python: Django, FastAPI, Flask or multer could
  hand it to the app as a field. A field name in the extended form (`name*=`) is refused, as are a
  repeated `name`, a part header continued on a second line and, in Java, a second Content-Disposition line. Unquoted values in lenient JSON are also checked on
  their own when they hold a space that Gson keeps.
- **Security: names in a form are checked as the app gets them.** A server script is refused when its
  file name is in the extended form (`filename*=`), holds characters that Django or `secure_filename`
  drops, or in Java is an encoded word, as mail uses. A form gets 413 when a file name is split into
  numbered pieces, in an unusual character set or over 4,096 characters, when a quoted name has a quote
  in it without a backslash, or, in Java, when a field name has an encoded word. Field and file names are
  now checked for SQL too, so a file whose name reads as an injection is refused with 403.
- **Security: Java checks the names of every part of a form.** A server script's file name, or a
  prototype key as a field name, wasn't seen after 64 KB of other parts, or after 33 KB of text. A form
  with more than 1,024 parts, as in Python, or more than 128 KB of part headers now gets 413.
- **Security: padding can't hide an attack in a path or from the route review.** An attack after 256 path
  segments wasn't checked, in Python, Node.js or Java. With `AIWAF_ROUTE_SCHEMA_MODE=enforce`, an attack
  after 512 other fields could be cleared, and types and strict inputs weren't checked there. All of
  a path's segments and a request's fields are now read.
  Remote code execution was looked for in only the first 16,384 characters of a value or uploaded file,
  and the checks for risky routes read only 256 form fields and 4,096 characters of a value. Both now read
  everything within the inspection limit.
- **Security: the route checks read more of what the app reads.** The checks for risky routes and strict
  inputs skipped a form that starts with `{` or `[`, and JSON with a byte order mark or, in Python, in
  UTF-16. In Java, the checks for risky routes read only the first value of a repeated parameter. In
  Node.js, they didn't read a body when AIWAF runs before the body parser. With
  `AIWAF_SQL_INJECTION_MODE=off` they now still read JSON and form bodies within the inspection limit, also
  a hapi payload kept as a stream or a file, and strict inputs and type checks still work.
  They also read each record of a body such as NDJSON. Strict inputs and type checks no longer miss a
  form that starts with `<` or `-` or holds a byte that isn't UTF-8, nor JSON with `NaN`, `1e999` or half
  an emoji. JSON sent with a form's type and an `&` in it is also read as a form, since the app may read
  either: with strict inputs, a text such as `?a=1&b=2` in it can then be refused.
- **Security: the route checks find the route however its path is written.** In Node.js, another letter
  case in the path skipped them in Express, as did mounting AIWAF on a prefix, and a parameter sent as
  `[id]`. In Java, an encoded letter, a `;name=value`, a double slash or `/./` in the path skipped them,
  and in an app with a context path they never ran. On Fastify and AdonisJS an encoded letter skipped
  them too. Django and FastAPI apps served under a prefix (`SCRIPT_NAME`, `root_path` or a mount) got none.
- **Security: strict inputs block when the general check only logs.** With `AIWAF_ROUTE_SCHEMA_MODE=enforce`,
  `AIWAF_SQL_INJECTION_MODE=monitor` turned strict inputs and type checks into log lines in Python, Java
  and the native Node.js pipeline. `AIWAF_PROFILE=monitor` still only logs.
- **Reliability (Node.js): a refused upload looks like a dropped connection.** AIWAF answers an attack
  found late in a form while the app is still reading it. The app used to see an ordinary end, so one
  that saves the raw body could keep a cut-off file as a whole one. It now gets `aborted` and an error,
  never `end`. What it then sends is dropped, where it could stop the process before, and the refusal
  also reaches the client when `compression` or `express-session` is in use, and on Koa, Fastify, hapi,
  Next.js and plain Node. An answer the app had already begun is cut off. With the native pipeline in
  monitor mode, such an attack is now only logged.
- **Security (Node.js): a short database failure no longer lasts until restart.** One locked SQLite file
  moved AIWAF to its CSV files for good, and addresses blocked in SQLite got through. It now tries the
  database again after five seconds. Until then the blocks, exemptions, countries and keywords it last
  saw still apply, and changes to the first three are written to SQLite afterwards, even if the app
  restarts first: they wait in `.pending.` files beside the CSV files. A working server picks up
  changes left there by the `aiwaf` command within a minute, and a removal made later in another process
  still wins (removal times are kept in a new table, `aiwaf_removals`). Removing a block, exemption or
  country also takes it out of the CSV file, so it can't return in a later failure. Changes the `aiwaf`
  command makes as another user, such as root, are stored too, or a warning names the file that can't be.
  A removal the database made succeeds even if that file can't be changed, with a warning. Java also makes its table again
  if the database was locked at startup.
- **Security (native Node.js pipeline on hapi): payloads a route decodes itself are checked.** With
  `parse: false`, a compressed body was read as text, which let attacks through and refused ordinary
  gzip bodies, and one given as a stream or a file (`output: 'stream'` or `'file'`) wasn't checked. gzip, deflate and br are now
  decompressed first, up to the size limit. JSON, forms and XML in another encoding get 413.
- **Security (Python, regular Node.js middleware): extra bytes can't hide an attack in a compressed
  body.** With zero bytes after its gzip data, a JSON body was checked as it was sent, still
  compressed, and the app read the attack in it. Both now read such a body as the app does. One cut
  short, one with other bytes after its end, or deflate data without its header gets 413.
- **Security (Python): a long file name can't hide an attack in a gzip body.** With the size limit
  raised past 64 KB, a gzip body whose header held a longer file name was checked still compressed.
- **Security (Python, Node.js): compressed JSON or XML sent as another type is checked.** A gzip,
  deflate or, in Node.js, br body with a type such as `text/plain` passed unread, so an attack in it reached an app that parses
  JSON whatever its type. One that is too large to check, or starts with 64 KB of empty compressed
  data, or is compressed more than once, gets 413. Other compressed files still pass. Plain JSON or
  XML that only claims to be compressed is checked too.
- **Changed (Python): request bodies are decompressed in Rust.** `aiwaf-rust` does it once for every
  check. Node.js keeps its built-in zlib, which is faster on large bodies.
- **Fixed (native Node.js pipeline): large uploads from exempt addresses or to exempt paths pass.** One
  was refused when a text field after the first 64 KB looked like an attack.
- **Security (Java, native Node.js pipeline): a blocklisted address is refused before its body is read.**
  It could hold a connection, and in Java a thread, by sending the body slowly. On Tomcat the
  connection is then closed, so such a client gets a plain-text 403 instead of the app's error page.
- **Security (Java): repeated `<!DOCTYPE` can't tie up a thread.** A 64 KB XML body took about two
  seconds to check, and four times as long at twice the size. The check now takes linear time.
- **Security (Python): bodies delivered in short reads are checked whole.** With a WSGI server whose
  `read(n)` returns less than the body still holds, Django and Flask requests were checked only up
  to the first read.
- **Node.js: simultaneous first requests no longer switch AIWAF to CSV files.** They raced to create
  the SQLite tables, and the losers moved the process to its CSV files until it restarted. The CSV
  blocklist is also read again only when it changes, so lookups don't slow down as it grows.
- **Security (Java): exempt paths could be reached with a disguised path.** Exemptions and path
  rules were matched against the URI as sent, but the servlet container drops `;` parameters and
  resolves `.` and `..` (also written `%2e`) before choosing a servlet. With the default exemptions,
  `/admin;.js`, `/static/../admin` and `/health/..;/admin` all reached `/admin` with every check
  but the blocklist skipped. They are now judged as the path the container serves. Java 1.4.2 and
  earlier are affected.
- **Security (Java): a forged `X-Forwarded-For` was believed behind some proxies.** Only the first
  `X-Forwarded-For` line was read, so behind a proxy that adds its own line instead of extending the
  client's (HAProxy, for example), the client's made-up address was taken as its own: it could slip
  past blocks and rate limits or get another address blocked. Every line is read now, in the HTTP
  filter and both WebSocket handlers. Java 1.4.2 and earlier are affected.
- **Security (Node.js): keyword learning could be made to block a real route.** On a 404 that
  looked like a scan, every segment of the path was learned, the app's own route words included,
  so about ten requests to `/invoices/db/...` made `invoices` a keyword that blocked every visitor
  to `/invoices/...`. Only segments that are scan words themselves are learned now, never the
  app's route words, the built-in list of normal words or exempt keywords, in regular and native
  mode, and in training on saved logs (`train.js`), which learned any word from a route with no
  successful hits in the logs. A learned keyword that is a word in the app's routes no longer
  blocks, so keywords learned this way before the upgrade stop blocking too. Route words come from
  Express's router and, through the Fastify and hapi plugins, from their route tables; other
  frameworks' routes aren't known. An older aiwaf-wasm,
  which can't skip route words, runs native mode without learning.
  Node.js 1.4.2 and aiwaf-wasm 0.2.18 and earlier are affected.
- **Fix (Node.js): the UUID check blocked visitors to `/user/<name>` routes.** It refuses any
  path under `/user/` that isn't a UUID, and where AIWAF can't list the app's routes (Fastify,
  for one) it ran even with no UUID routes, so every visitor to a route such as `/user/:name`
  was refused and blocklisted. On Express it did the same once any route mentioned `uuid`. The
  built-in prefix is now checked only for routes with a `uuid` parameter, or for unmatched paths
  when the app has UUID routes; a `uuidRoutePrefix` or `uuidResolver` the app sets (`uuid_prefix`
  natively) still checks every path under it. The Fastify plugin now passes route parameters.
- **Security (Node.js): an exempt path also exempted look-alike paths.** Exempt paths were matched
  as text prefixes, so exempting `/health` also exempted `/healthz`, `/healthcare/...` and
  `/health-admin`, which then skipped every check. Native mode set up on its own exempts `/health`,
  `/robots.txt` and `/sitemap.xml` by default, so an injection to `/healthcare/records` passed.
  A path is now exempt when it is the exempt path or below it, as in Python, Java and PHP: in
  regular mode, the exemption store, aiwaf-wasm and native mode's rate count. Node.js 1.4.2 and
  aiwaf-wasm 0.2.18 and earlier are affected.
- **Security (Node.js): geo rules followed the country a client claimed.** The bundled IP
  database was never read: it was opened with maxmind's `openSync`, which maxmind 4 replaced and
  which only throws, and its records were read as `country.iso_code` while IPinfo's name
  `country_code`. Every lookup fell back to the request's `x-country-code` header, read from
  anyone, so a client chose its own side of a country block or allow list. The database is now
  opened with `new Reader(...)` and read by either field, and the header is believed only from a
  trusted proxy, as Java reads `X-Country`. The regular geo check also now finds the client address
  with `AIWAF_TRUSTED_PROXIES` and `AIWAF_PROXY_HEADER`, as the rest of the middleware does.
  Node.js 1.4.2 and earlier are affected, regular and native mode.
- **Security (Java): behind a proxy on a private network, no request was checked.** Java trusted
  only loopback proxies by default, so a container or Kubernetes ingress at a private address was
  taken for the client, and private addresses are exempt by default: every request behind it,
  attacks included, was let through. Java now trusts loopback, RFC 1918, link-local and IPv6
  unique-local proxies by default, as Python, Node.js and PHP do. Set `aiwaf.trusted-proxies` to
  keep the old default. Java 1.4.2 and earlier are affected.
- **Form timing no longer blocks visitors for an API call after a page load.** Python, Node.js and
  both native pipelines (aiwaf-rust and aiwaf-wasm) remembered one page load per address and timed
  any POST to any path against it, so a web app that loaded and then called its own API within
  `AIWAF_MIN_FORM_TIME` had its address blocklisted, as did everyone sharing that address. Only
  HTML form posts (`application/x-www-form-urlencoded`, `multipart/form-data`) are now timed, as
  PHP times them, against the page they came from: its `Referer`, else the path posted to. A POST
  long after a page load gets `page_expired` only if it is a form from that page. Node.js's regular
  middleware also forgets the oldest of its remembered page loads past 100,000.
- **Security: a request body could skip the injection check by its content type.** Python and
  Node.js native mode read only JSON, form, XML and multipart-form bodies, so a JSON body sent as
  `text/plain`, `application/octet-stream` or with no type reached apps that decode it anyway
  (`json.loads(request.body)`, `get_json(force=True)`) unchecked. Java skipped every `multipart/*`
  type but form data, so a body labelled `multipart/mixed` reached a `@RequestBody String` endpoint.
  Python and Node.js now read a POST, PUT, PATCH or DELETE body of any other type, as PHP does,
  and check it when it fits the inspection budget and starts with `{`, `[` or `<`; binary uploads
  pass as before. Java reads every body but forms the container parses, with the size limits any
  raw body has. Python 1.4.1, Node.js 1.4.2 and Java 1.4.2 and earlier are affected.
- **Security: Flask and FastAPI rate-limit memory no longer grows without limit.** Their default
  in-process store ignored expiry, and the `memory` backend dropped an entry only when its key came
  back. Rate limits count by address and path, so a client requesting distinct URLs left an entry
  for each one, until the process ran out of memory. Expired entries are now swept at most once a
  minute, and a store keeps at most 100,000 entries, dropping those closest to expiring.
- **Rate limits count an IPv6 client by its /64 network.** A machine is usually given a whole /64,
  so counting each IPv6 address separately let one client use a fresh address for every request
  and never be limited. IPv4 addresses, and IPv6 addresses carrying one, are counted as before.
  Python, Node.js, Java and aiwaf-rust (Python's native mode) all changed.
- **Node.js no longer blocks steady, slow clients as a flood.** The flood check compared a
  client's whole request history with `FLOOD_REQ`, not the requests inside the window. With an
  external cache such as Redis that history was never trimmed and each request renewed its
  expiry, so a client polling once a minute was blocklisted after about 200 requests. A flood is
  now `FLOOD_REQ` requests inside `WINDOW_SEC`, as in Python, and the list is trimmed to the newest
  entries any limit needs, where the cache supports `lTrim`.
- **Java no longer refuses new clients when its rate table is full.** Rates are counted per
  address and path by default, in a table of at most `maxRuntimeStateEntries` (10,000) keys, so a
  busy site with IDs in its paths filled it within a window and every new client got 429 "Rate
  limiter capacity exceeded". A full table now makes room by dropping up to a tenth of its keys,
  least recently seen first, among clients still under the limit. A client that has reached the
  limit keeps its count, so filling the table with new keys still can't reset it.
- **Security: a route's own rate window is counted in full.** A path rule's `RATE_LIMIT` may
  set a longer window than the default (5 login attempts an hour, say). Where requests are
  counted per address rather than per path, every route shared one count, and each request cut
  it to its own window, so the longer window was only ever counted over a few minutes: six
  attempts in ten minutes, against a limit of 5 an hour, went through. A route with its own window
  now keeps its own count per address, which the other routes' requests neither shorten nor add to.
  This affects Node.js, which always counts per address (its regular middleware also dropped such
  counts after twice the default window); Python with `AIWAF_RATE_KEY_MODE=ip`; the native
  pipelines in Python and Node.js with `rate_key_mode` `ip`; and Java with the `GLOBAL_IP` scope.
- **Security: a permanent block stays permanent.** When an address an admin had blocked
  permanently was blocked again automatically (a flood, the training run, an anomaly), the new
  block replaced it with a timed one, and the address was let back in once that ran out. A later
  block now adds to a permanent block's record and leaves it permanent; only unblocking removes
  it. Fixed in Python (Flask, FastAPI, Django and both storage engines), Node.js and Java.
- **Security: Node.js native mode counts a path however it is written.** Express sends `/LOGIN`
  and `/login/` to the `/login` handler, but each was counted on its own. With a shared counter
  (to share counts across workers), changing the case of a path gave a fresh count each time, so a
  login limit could be passed without end; the built-in engine still counted `/login/` apart from
  `/login`. Counts now use the path in lowercase, with repeated and trailing slashes removed.
- **Security: no default exemption skips checks on pages that run the app.** Django exempted
  `/admin/`, `/admin/login/`, `/login/`, `/accounts/login/`, `/auth/login/` and `/signin/` from
  every check by default, so login forms had no brute-force limit and the admin had no injection
  checks. Flask, FastAPI and Java exempted any path ending in a static-file extension (`*.js`,
  `*.css`, `*.png` and others), which also matched routes ending in a parameter, such as
  `/users/a.js`, so adding an extension skipped every check. Neither is a default any more;
  static folders such as `/static/` and `/assets/` stay exempt. A site that wants either back
  can list it in `AIWAF_EXEMPT_PATHS` (Java: `exemptPaths`).
- **Static folders are found automatically.** In place of the `*.js`-style defaults, AIWAF
  reads where the app serves static files and exempts those folders: Django's `STATIC_URL` and
  `MEDIA_URL`, Flask's static folders (the app's and each blueprint's), FastAPI's `StaticFiles`
  mounts, and Spring's static resource handlers. A folder is not exempt when another route or
  view could answer under it (a Django download view under `MEDIA_URL`, a catch-all page route,
  a Spring `/{*path}` controller), or when it covers the whole site. Folders match by exact
  letter case, as the frameworks route. Django's native mode doesn't use them.
  `AIWAF_EXEMPT_STATIC = False` (Spring: `aiwaf.exemptions.static=false`) turns this off.
- **Static files stay exempt where the folder defaults used to cover them.** Flask's and
  FastAPI's native mode now let the app's static folders and `StaticFiles` mounts through, by
  exact case, as the regular middleware does. In Spring, a GET or HEAD for a file that a resource
  handler mapped at `/**` holds (Spring Boot's `classpath:/static/`) is exempt when no controller
  answers that path for any method, and so is one for a file of the WAR itself (outside
  `WEB-INF` and `META-INF`) that the container's default servlet serves, through
  `configureDefaultServletHandling()` or beside a DispatcherServlet on a sub-path. Spring's
  handlers decide only for requests the container sends to DispatcherServlet, so a `.jsp` page
  that exists as a file still runs every check, and the detected static folders exempt only
  requests that go to DispatcherServlet, not a `.jsp` page or another servlet under them. Without these, a
  visitor loading a page's assets was rate-limited and then blocked.
- **Uploads named to become scripts on Windows, or server config files, passed.** The
  upload rule needed the script extension last, so `shell.php.`, `shell.php ` and
  `shell.php::$DATA`, which Windows saves as `shell.php`, got through, and `web.config` and
  `.user.ini`, which make IIS and PHP-FPM run other uploads as code, weren't listed. Both are now
  refused as `rce_script_upload`, as are Perl CGI scripts (`.pl`).
- **Multipart forms that parsers read differently are refused.** A crafted form could hide a text
  field from the checks: a boundary in the body or `Content-Type` that the app doesn't use, a
  field made to look like a file, bare LF or a missing line break around a boundary, parts after
  the closing boundary or past the 1,024th, and base64 fields, which Django decodes. Python,
  Node.js and PHP now read forms by the `Content-Type` boundary and answer 413 to these shapes,
  which browsers and ordinary clients don't send. In Node.js, a file sent without a
  `Content-Type` is also checked as text, since formidable passes it on as a text field; a binary
  file sent that way can now be refused by mistake, which giving it a type avoids. In Python,
  `monitor` mode no longer refuses a text field over the budget. Needs aiwaf-rust 0.2.24 and
  aiwaf-wasm 0.2.19.
- **Security: attacks after or inside markup are found.** A JSON value, form field or body starting
  with `<` was checked only by its attribute values and the text between its first 512 tags, so an
  attack after `<i>x</i>` passed. Whatever isn't a well-formed tag is now checked as text, with
  character codes such as `&#39;` decoded and text joined across CDATA sections and comments.
  UTF-16 XML is read too, and XML that defines its own entities, or declares UTF-7 or EBCDIC, gets
  413.
- **Security: character sets that hide an attack are refused.** Some frameworks decode a body by the
  character set it declares, and in UTF-7 or EBCDIC, or UTF-16 inside a form, an attack looked like
  ordinary text here. Bodies and form fields that declare one now get 413. UTF-8, ASCII,
  ISO-8859, Windows-125x and KOI8 pass, as do UTF-16 and UTF-32 for JSON and XML. Java reads those
  by their bytes, as JSON parsers do. Thai and Mac encodings pass too, except Mac Arabic, Hebrew and
  Symbol. Needs aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
  In Java, plain text declared as UTF-16 is checked whatever its first character is. A request
  without a body is never refused for its character set.
- **Security: bodies in Shift_JIS, EUC-JP, GBK, Big5 and EUC-KR are checked.** JSON, XML and
  URL-encoded forms are decoded by the character set they declare and checked both decoded and as
  sent, since the second byte of a character can look like a letter or a backslash. A body that isn't
  valid in its character set, names two of them, or is compressed with gzip or deflate gets 413 (Java
  and PHP inflate it first). So does a multipart form or part that declares one, as its files aren't text;
  browsers don't declare one. In Node.js's native pipeline the size limit applies to the
  decoded text, which can be about 1.5 times as large. Python and Node.js decode in the Rust engine.
  Needs aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
- **Security (Java): text after a JSON document is checked.** A value that starts with `{}` or `[]`
  was taken for JSON, and SQL injection after it passed. Java 1.4.2 is affected, so update it.
- **Security (Python, Node.js): each record of newline-delimited JSON is checked.** An attack written in
  `\u` escapes passed when another record followed it. Needs aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
- **Security (Python, Node.js): JSON in a form field or query parameter is checked by its values.** An
  attack written in `\u` escapes passed there, as in `payload={...}`. As in a JSON body, more than 4,096
  values in such a field get 413. Needs aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
- **Security (Python, regular Node.js middleware, Java): a JSON body that is one string is checked by
  its text.** An attack written in `\u` escapes passed there, and in Java also in records after a
  first line that was a number or string. Python and Node.js need aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
- **Security (native Node.js pipeline): JSON and markup in a multipart text field are checked by their
  values.** Attacks written in `\u` escapes or HTML entities, and prototype keys, passed there. Needs
  aiwaf-wasm 0.2.19.
- **Security (Python, Node.js, Java): JSON text sequences are checked record by record.** An attack
  written in `\u` escapes passed in `application/json-seq`, where a 0x1E byte comes before each record.
  In Python and Node.js it also passed in JSON sent as a form field's name. Those two need aiwaf-rust
  0.2.24 and aiwaf-wasm 0.2.19.
- **Security (Python, Node.js): JSON records are checked whatever the first one is.** A body such as
  `application/x-ndjson` or `application/json-seq` whose first record was a number, a string or null
  passed unread, also as `text/plain`. Like JSON, these types now get 413 past the size limit, or when
  consumed or compressed in a way AIWAF can't read.
- **Security (Python, Node.js, Java): JSON records are found whatever separates them.** An attack
  written in `\u` escapes passed in a record after a space, a comma, nothing at all, or a line end such as
  U+2028, or after a line that isn't JSON. In Python and the regular Node.js middleware it also passed after a byte that isn't UTF-8.
  Python and Node.js need aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
- **Security (Java): `NaN` or a very long number can't hide an attack in JSON.** Such a document was checked
  as plain text, so an attack written in `\u` escapes passed. One with a number of over 1,000 digits, a name
  of over 50,000 characters or 1,000 nested levels now gets 413.
- **Security (Java): every form body is checked.** Tomcat gives a form's fields only for POST, and a
  multipart form's parts only to a servlet with a multipart config, so any other form reached the app
  unchecked, as with PUT, Spring's `FormContentFilter` or an app that parses uploads itself. So did a body
  whose type only starts like a form's. AIWAF now reads these itself, up to `maxRequestBodyBytes`. A
  multipart form that parsers could read differently, or whose text fields are over
  `requestBodyInspectionBytes`, gets 413, but not on an exempt path or address, nor in monitor mode, which checks what fits. An
  upload over the servlet's own limits still reaches the app, which gets the container's error.
- **Security (Java): every line of a repeated header is checked.** An attack in a second `Cookie` line, or
  a second line of any other header, passed. Each line is checked alone too, for attacks that count only at
  the start of a value.
- **Security: lenient and repeated JSON can't hide an attack.** One written with escapes or split over lines passed in JSON
  that only lenient parsers read, as with names without quotes, comments, a trailing comma or a tab in a
  string, and in the first of two values with the same name. So did a prototype key, and an attack that
  counts only at the start of a value, also in a JSON body that is one string. A value that only quotes
  such a key in a snippet of code still passes.
- **Security: every form field is checked on its own.** Fields after the 512th weren't, so an attack that
  counts only at the start of a value, as `1 OR 1=1` does, passed in a later one.
- **Security (Python, Node.js): a no-break space can't hide JSON sent as another type.** Such a body passed
  unread when it started with one, or with U+0085, U+2028 or another space that apps strip.
- **Security (Java): a byte-order mark can't hide an attack in JSON.** A body that started with one was
  checked as plain text, so an attack written in `\u` escapes passed.
- **Security (native Node.js pipeline): `%22` or `NaN` can't hide an attack in JSON held in a string.**
  Such JSON was read only after URL decoding, which broke it. Needs aiwaf-wasm 0.2.19.
- **Security: attacks split by invalid bytes are found.** Some applications drop bytes that aren't
  valid UTF-8, which joins a word that such a byte split, so the attack passed. Text holding any is
  now also checked without them, and a JSON document that reads only once they're dropped is checked
  by its values. Needs aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
- **Security: a quoted condition in a tag's attribute is found.** A value starting with a tag could
  hold a short condition that needs both of the attribute's quotes, as in `<a b='=id='>`, which
  wasn't recognized. Needs aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19.
- **Text that looks like an upload is checked as text.** An ordinary form, a compressed body, a form
  field or a WebSocket message could start with what looks like an uploaded file, and an attack in
  the rest of it wasn't checked. Python and Node.js now read a body as an upload form only
  when its `Content-Type` says so. Java, where only raw bodies and WebSocket messages were
  affected, no longer uses a fixed marker for its forms. Needs aiwaf-rust 0.2.24 and aiwaf-wasm
  0.2.19.
- **Native mode in Node.js accepts binary uploads.** It answered 403 `content_nul_byte` to a form
  with a zero byte near its start, as most images and archives have. Zero bytes are now allowed in
  a file's content and still refused in text fields and headers. Text that only looks like a form
  is checked as text there. Needs aiwaf-wasm 0.2.19.
- **JSON sent as another type is refused past the budget.** Padding a `text/plain` JSON body past
  `AIWAF_PAYLOAD_MAX_BYTES` skipped the check in Python and Node.js. A body starting with `{`, `[`
  or `<` now gets 413 there, as `application/json` does. Other large uploads still pass. Leading
  whitespace, of any length, no longer hides such a body.
- **JSON bodies on GET, OPTIONS and other methods are checked.** A body that looks like JSON or
  XML but is sent with another type or none was checked only on POST, PUT, PATCH and DELETE. Any
  method that sends a body now gets the same check, in Python, Node.js and PHP.
- **Numeric parameters could carry an always-true condition.** After a bare number, `OR`
  or `AND` needed a comparison to count, so `1 OR TRUE`, `1 OR NOT FALSE`, `1 || 1` and `1 XOR 0`
  passed the SQL check. `TRUE`/`FALSE` after `OR` or `AND`, and `||`, `&&` and `XOR` after a number,
  now count. Text such as "1 or 2 people" still passes. Applies to aiwaf-rust 0.2.24,
  aiwaf-wasm 0.2.19, Java and PHP.
- **The Flask example apps no longer install with the package.** `example_app.py`,
  `example_csv_app.py` and `example_full_app.py` moved from `aiwaf.flask` to `examples/flask/` in
  the repository, with the two demo apps `test_all_middlewares.py` (now `all_middlewares_app.py`)
  and `test_middleware_integration.py` (now `integration_app.py`), which ran with `debug=True`. Their admin routes let any visitor allowlist or block an address with a plain
  GET, so they are examples to read, not modules to run or copy.
- **Request logs no longer hold spreadsheet formulas from clients.** Python's and Node.js's
  request logs, and the native engines' logs, now write a value starting with `=`, `+`, `-`, `@`,
  a tab or a carriage return (a User-Agent such as `=HYPERLINK(...)`) with a leading apostrophe,
  so a spreadsheet shows it as text, as PHP's and Java's logs already did. `-` and negative
  numbers are kept as they are. Needs aiwaf-rust 0.2.24 and aiwaf-wasm 0.2.19 for native mode.
- **Request bodies are checked whatever order the app reads them in.** Node.js's regular
  middleware now reads and checks a JSON, form or XML body that no parser has read yet, as native
  mode does, so mounting AIWAF before `express.json()` or using per-route parsers no longer skips
  the body check; a body past `AIWAF_PAYLOAD_MAX_BYTES` gets 413. In Python (Flask, FastAPI,
  Django) and Node.js, a multipart text field after a large file is checked as the app reads it,
  each part on its own, and the request is refused with 403 before the field reaches the app. A
  single text field larger than the budget gets 413. File contents still pass unread. The last field
  of a form that never closes is checked too, since Django passes it on.
- **Default exemptions no longer list folder names.** Flask, FastAPI, Java and PHP exempted
  `/static/`, `/assets/`, `/css/`, `/js/`, `/images/`, `/img/` and `/fonts/` from every check, in
  any letter case and whatever the app routed there. The detected static folders and
  `AIWAF_EXEMPT_PATHS` cover real static files.
- **Path manifests mark a route static only when a file view serves it.** A route under
  `/static/`, `/media/` or `/assets/`, or ending in `.js` and similar, was marked static and lost
  header validation, AI anomaly detection and the honeypot, though every route listed is the app's.
- **Header checks no longer skip paths by file extension.** The browser-header check skipped any
  path ending in `.js`, `.css` and similar, or under `/static/`, `/media/` or `/assets/` in any
  letter case, so a bot could pass it on any route ending that way. Django and FastAPI now skip
  only the detected static folders, by exact case; Node.js skips only folders listed in
  `AIWAF_STATIC_PATHS`; native modes skip none.
- **Faster request checks.** Measured on ordinary requests (many clients, an ID in each path):
  - Node.js native mode adds about 145 µs per request instead of 345. The exempt path prefixes
    are read once per `storeCacheSeconds`, not once per new path, and the client address is
    resolved once per request.
  - Node.js regular mode adds about 405 µs instead of 675. The exemption answer and the blocklist
    are read once per request instead of twice, and the in-memory rate counter no longer copies
    each client's history on every read and write.
  - Java takes about 85 µs per request instead of 117. Each exempt list is normalized once and its
    wildcard patterns compiled once, rather than on every check. When its runtime tables are full
    of entries that can't have expired yet, it no longer scans all of them on every request with a
    new key (262 µs per request before).
  - Python builds the exempt-path rules once per exempt list, about 40 µs less per request in Flask.

## Python 1.4.1 / Node.js 1.4.2 / aiwaf-rust 0.2.23 / WASM 0.2.18 — published; Java 1.4.3 — carried into the release above

- **Release note:** tag `rust-v0.2.23` and `wasm-v0.2.18` first, then `python-v1.4.1`, `js-v1.4.2`
  and `java-v1.4.3`. Python and Node.js also run with the older native packages, matching bots in
  their own language until these are installed. Java 1.4.3 also carries the Java changes in the
  sections below.
- **Security: a Google Cloud server no longer passes as Googlebot.** The crawler check accepted
  reverse DNS names under `googleusercontent.com`, which Google Cloud gives to its customers'
  servers, so anyone renting one could skip the header checks with a Googlebot User-Agent. Only
  `googlebot.com` and `google.com` names count now. Python 1.4.0 and Node.js 1.4.1 are affected;
  Java 1.4.3 is not published yet and gets the fix.
- **A failed DNS lookup is tried again after five minutes.** It was cached for a day like a real
  answer, so a short DNS outage refused genuine crawlers for that long.
- **Known bots are matched by their published IP ranges, before any DNS.** The first request from
  a crawler used to wait for a DNS lookup. Every package now carries the ranges Google,
  Bing, Apple, OpenAI, Anthropic, Perplexity and Ahrefs publish, and DNS is asked only for a search
  crawler or AhrefsBot at an address outside them.
- **Behavior change: confirmed AI search bots and AI assistants are let in by default** (OAI-SearchBot,
  PerplexityBot, Claude-SearchBot, ChatGPT-User, Perplexity-User, Claude-User). The search bots and
  ChatGPT-User were refused for having "bot" in their User-Agent. AI training bots
  and AhrefsBot stay refused unless `AIWAF_ALLOWED_BOTS` names them or their category (`ai_training`,
  `seo`); an empty list refuses AI search bots and ChatGPT-User again. Perplexity-User and Claude-User
  still pass the ordinary header checks from any address, as their User-Agents have no word those refuse. A User-Agent your own block list
  refuses stays refused.
- **Range matching runs in Rust for Python and Node.js** (`identify_bot` in aiwaf-rust and
  aiwaf-wasm). An older native package, or one with older ranges, isn't used for it and the same
  match runs in Python or JavaScript. `scripts/sync_bot_registry.py` refreshes the ranges and
  keeps every runtime's copy the same; a test fails when one differs.
- **New outbound requests: the AI bots' IP lists are downloaded every day (`AIWAF_BOT_LIST_REFRESH`).**
  This is on in the `balanced` (default) and `strict` profiles and off in `monitor`; set it to `false`
  to turn it off. These
  bots publish no DNS names, so one at an address its provider added after your AIWAF release was
  refused until you updated. AIWAF fetches the lists of the bots you allow from
  openai.com, perplexity.ai and claude.com, in the background and only when such a bot visits. A list
  with any private, malformed or unusually wide range is refused whole. If a download fails, the last
  good list is used for up to seven days, then the one AIWAF came with.
- **Fixed: a crawler's DNS check held up a FastAPI worker.** The lookup ran on the event loop, so a slow
  one delayed every other request. It now runs in one of a few threads kept
  for these lookups, so slow ones don't use up the threads your endpoints need, and requests from one
  address share a lookup. When too many addresses are waiting for one, further requests that need a
  lookup get a 503 at once. So that false crawlers can't crowd out genuine ones, each search engine has
  its own threads and queue, one network can use only a few of them, and networks where DNS has
  confirmed a crawler in the last week have their own. Python 1.4.0 is affected.
- **Java checks request bodies about twice as fast.** A 2 KB JSON body takes about 0.9 ms, from 1.6 ms, and
  an 8 KB one about 2.9 ms, from 5.6 ms. The check finds the same SQL names as before.
- **Fixed: Flask's native mode ignored `AIWAF_VERIFY_CRAWLERS=False`.** It kept checking search
  crawlers. Python 1.4.0 is affected.

## Python 1.4.0 / Node.js 1.4.1 / aiwaf-rust 0.2.22 / WASM 0.2.17 / Java 1.4.3 — prepared

- **Release note:** tag `python-v1.4.0`, `js-v1.4.1`, `rust-v0.2.22`, `wasm-v0.2.17` and, if it
  is still unpublished, `java-v1.4.3`. Publish aiwaf-rust and aiwaf-wasm first, so the native
  pipelines get the crawler check. Python 1.3.9 and Node.js 1.4.0 are already published; Java
  1.4.3 also carries the Java changes in the section below.
- **Search engine crawlers are checked by DNS, and a User-Agent alone never blocklists (Python,
  Node.js and Java):** a User-Agent naming Googlebot, Bingbot, Applebot, YandexBot or Baiduspider
  was trusted as sent, so any client could skip the header checks by claiming to be one. Now it
  passes only when the address's reverse DNS name belongs to that search engine and resolves back
  to it (cached for a day); otherwise it is refused. Link previews and uptime monitors are still
  trusted on their User-Agent. A refusal for the User-Agent alone (a script's agent, an unverified
  crawler) no longer adds the address to the blocklist in Django, Flask, FastAPI or Node.js, since
  a User-Agent is easy to get wrong and easy to change. `AIWAF_VERIFY_CRAWLERS` (default true; Java
  `verifyCrawlers`) turns the DNS check off; FastAPI's `trust_legitimate_bots` also skips it. The
  native pipelines get the verdict from the adapter, which needs aiwaf-rust 0.2.22 and aiwaf-wasm
  0.2.17; with an older one the adapter warns and trusts claimed crawlers as before.

## Python 1.3.9 / Node.js 1.4.0 — released (Java 1.4.3 not yet published)

- **Release note:** tag `python-v1.3.9`, `js-v1.4.0` and `java-v1.4.3`. No Rust or WASM release
  is needed. Java 1.4.3 was not published with the release below, so it also carries that
  release's Java changes.
- **`AIWAF_PROXY_HEADER` (Python, Node.js and Java):** names the header a trusted proxy sets:
  `x-forwarded-for`, `x-real-ip`, or `auto` (the default, unchanged: X-Forwarded-For, then
  X-Real-IP). Behind a proxy that writes only one of them, the other reaches AIWAF straight from
  the client, so a client could choose its own address; naming the header closes that. It can be set where
  `AIWAF_TRUSTED_PROXIES` is: Django settings, Flask config, the Node.js `proxyHeader` option, or
  Java's `aiwaf.proxy-header` and `security.proxy_header`. The Rust and WASM walks are unchanged:
  each runtime drops the other header before calling them.
- **Django view methods are read through every decorator layer, and guesses are marked
  (Python `init`):** a decorator factory that enforces methods (`@endpoint(methods=("POST",))`)
  under another decorator such as `csrf_exempt` was missed, so the view's methods were guessed
  from its source and came out as GET only. Every `__wrapped__` layer is now checked for DRF
  actions, a class view, `http_method_names` or a method list in its closure. Reading
  `request.data`, `request.body` or `get_json` counts as taking a body (POST). When the methods
  are only guessed, the manifest entry has `methods_inferred: true`, and Bouvane proposes no edge
  method allowlist for it, since a guessed set may leave out a method the view serves. Flask and
  FastAPI mark theirs the same way when neither the route nor its view declares any, as for a
  Starlette `WebSocketRoute`.
- **Next.js methods the code doesn't declare are marked as guesses (Node.js `init`):** a Pages
  Router API handler serves every method, but its methods were read from the strings in its
  code, so one that only checked for POST was recorded as POST alone although it also answers
  GET. Pages were recorded as GET only, though server actions POST to them. These routes, and
  routes known only from build output, now have `methods_inferred: true`, kept when entries for
  one path merge, so Bouvane proposes no edge method allowlist for them. App Router route
  handlers declare their methods by their exports and are not marked.
- **Java methods the source doesn't declare are marked as guesses (Java `init --source`):** a
  `@RequestMapping` with no `method`, or one naming a constant, was recorded as GET and POST,
  though Spring serves every method there. A `@WebServlet` got its methods from the `doGet`,
  `doPost`, … it declares, so one inheriting `doPost` from its own base servlet came out GET only,
  and one overriding `service()` was missing methods it answers. These routes now have
  `methods_inferred: true`, kept when entries for one path merge, so Bouvane proposes no edge
  method allowlist for them. `init --app` and `--class` read Spring's own mappings and are
  unchanged.
- **More routes get a complete inputs list (Python `init`):** fewer routes fall back to loose
  edge rules, and nothing is guessed:
  - A project decorator on a view is read with it: the inputs its wrapper reads count for the
    view, and a raw body read there makes the view incomplete. A decorator applied inline
    (`endpoint("scope")(impl)(request)`) reads both. Before this, decorators were not read, so a
    view whose decorator read a name was reported complete without it. Flask decorators reading
    the global `request` are included.
  - `Form(request.POST if request.method == "POST" else None)` is read as the form.
  - `if request.GET:`, `len(...)`, `isinstance(...)`, `bool(...)` and `type(...)` on a container
    read no names. A raw body that is only sized (`len(request.body)`) and never parsed is still
    `raw_body`.
  - Assigning `request.data = json.loads(request.body)` is not a whole read; the names are found
    where `request.data` is read. Assigning to any other request attribute stays incomplete.
  - A chained call such as `factory(x)(impl)(request)` is no longer mistaken for a call to
    `factory`.
  - allauth's `get_authentication_records(request)` is a safe request call.

## Python 1.3.8 / Node.js 1.3.10 / aiwaf-rust 0.2.21 — released

- **Release note:** tagged `rust-v0.2.21`, `python-v1.3.8` and `js-v1.3.10`. Java 1.4.3 was
  prepared with it but not published; its changes here ship in the release above. No WASM
  release is needed. Python still requires `aiwaf-rust>=0.2.20`; with 0.2.20 a blocklisted IP is
  counted under `ip_keyword_block` instead of `blocklist`, and nothing else differs.
- **aiwaf-rust 0.2.21:** the native pipeline reports a request from an already-blocklisted IP
  with the stage `blocklist`. Django's native middleware treats that stage as the IP and keyword
  middleware's when deciding whether the regular logger saw the request, so logging is unchanged.
- **`ExemptPath.path` is at most 255 characters (Python):** Django's system check warned on MySQL
  (`mysql.W003`) because the field was unique with `max_length=500`. AIWAF ships no
  migrations, so existing tables are not changed and keep working; new tables get
  `varchar(255)`. `add_exemption` now logs a warning and skips paths over 255 characters
  instead of failing in the database.
- **Native pipeline & runtime telemetry accuracy (Python, Node.js, Java):**
  - Python `CSVPipeline.finish` now counts a telemetry block only when the native payload is
    non-`"null"` (previously `result[0]` checked the HTTP status integer, counting every response
    as a block), and `CSVPipeline.begin`/`finish` report the stage name (`blocked_stage`) instead
    of always `"native_pipeline"`.
  - Requests rejected because an IP is already blocklisted are consistently reported as
    `"blocklist"` across Python (Django, Flask, FastAPI), Node.js (`wafMiddleware` / `nativePipeline`),
    and Java (`RuntimeTelemetry.count`).
  - Java `RuntimeTelemetry.RULES` now includes `honeypot_timing`, `honeypot_page_expired`,
    `ip_keyword_learned_block`, `rate_limit_capacity`, and `geo_allowlist`.
- **Node.js `exemptionStore.addPath` exact check:** checks for an exact existing `path_prefix`
  row before inserting instead of calling prefix-matching `isPathExempt`, so adding `/api/admin`
  when `/api` is already exempt saves `/api/admin` independently.

## Node.js 1.3.9 / Java 1.4.2 — released

- **Release note:** tag `js-v1.3.9` and `java-v1.4.2`. Python stays at 1.3.7; no Rust, WASM or
  Python release is needed.
- **`payload_type` is the request body's type (Node.js, Java):** the manifest's
  `payload_type` said `json` for routes that take a form, because it was guessed from how the
  handler reads the body (`req.body`) or from a JSON response (`@RestController`). Consumers
  that build Content-Type rules from it (Bouvane's edge proposals, for one) would reject the
  route's real requests. It now comes from what parses the body:
  - Express: the body parsers that run for the route, on the app, a router above it or the
    route itself (`express.json()`, `express.urlencoded()`, multer). A route parsing both JSON
    and forms, or text or raw bodies, gets no `payload_type`, and neither does a route with no
    body parser (Express never fills `req.body` there) or one that takes no body.
  - Spring (source scans and runtime init): the mapping's `consumes`, the method's or else the
    class's `@RequestMapping`; without one, `@RequestBody` means JSON and `@ModelAttribute`,
    `@RequestPart` or a body method's `@RequestParam` mean a form. A JSON response alone no
    longer sets it.
  - One path served by several handlers (a GET and a PUT) reports the type they agree on;
    handlers that take different or unknown body types leave it out.

## Python 1.3.7 / Node.js 1.3.8 / Java 1.4.1 — prepared

- **Release note:** tag `python-v1.3.7`, `js-v1.3.8` and `java-v1.4.1`. No Rust or WASM release
  is needed: Python still requires `aiwaf-rust>=0.2.20` and npm `aiwaf-wasm ^0.2.16`.
  `aiwaf-telemetry` 0.1.0 is on PyPI, npm and Maven Central; AIWAF does not depend on it.
- **`aiwaf init` reports to aiwaf-telemetry when it is installed (Python, Node.js, Java):**
  nothing changes without the optional `aiwaf-telemetry` package. With it, the first `init` or
  `manifest` run in a terminal asks once whether to send anonymous reports (never in CI, and
  `AIWAF_TELEMETRY` or `DO_NOT_TRACK` decide without asking). After a yes, every run sends one
  report: the outcome, the step that failed (`usage`, `app_load_failed`, `no_app`,
  `framework_unknown`, `build_failed`, `audit_failed`, `empty_manifest`), the number of routes,
  and how many have incomplete inputs, with their reason codes. Paths, file names, routes and
  reason details are never sent. A crash in AIWAF's own steps is reported by type and AIWAF's
  stack frames; errors loading the app are not. Java finds the client by reflection, so
  aiwaf-java gains no dependency.
- **`pip install "aiwaf[telemetry]"` installs the client:** the new `telemetry` extra requires
  `aiwaf-telemetry>=0.1.0`. The npm package and aiwaf-java still don't depend on it.
- **Tests run `aiwaf init` with the published aiwaf-telemetry 0.1.0 (Python, Node.js, Java):** each
  runtime starts `init` in its own process against a local endpoint and checks the one event it
  sends, a missing app reported without a crash, that nothing is sent without consent or with
  `AIWAF_TELEMETRY=off` / `DO_NOT_TRACK=1`, and that no route, file or parameter name is sent. It
  is a test dependency in CI's Python packages, `js/package.json` devDependencies and the
  test scope of `java/pom.xml`.
- **Python `aiwaf.__version__` matches the package:** 1.3.6 reported 1.3.5. A test now keeps it
  equal to `pyproject.toml`.

## Node.js 1.3.7 — released

- **Release note:** npm 1.3.7 is on npm and requires `aiwaf-wasm ^0.2.16`; no other package
  changes. Tag `js-v1.3.7`.
- **Release gate:** each command `scripts/verify_release_artifacts.py` runs is stopped after
  10 minutes (`AIWAF_RELEASE_GATE_TIMEOUT`), with its children, and fails printing what it
  wrote; the Node check bounds each `aiwaf init` at 2 minutes and prints its progress. It also
  reads npm 12's `npm pack --json` output.
- **Node.js `init` and `manifest` find unexported Fastify, Hapi and Koa apps:** an app that only
  called `app.listen()`, `server.start()` or `http.createServer(app.callback()).listen()` was
  found only for Express, so these failed with "No app found" unless the app was exported or
  routes were passed with `--routes`. While the app loads, the project's own Fastify factory,
  `Hapi.server` / `Hapi.Server` and Koa class now record each instance they make. The app is the
  one serving a recorded server, or, once the wait is over, the last one made. Exports still
  come first, `--export` never falls back, and `listen()` is still recorded rather than bound.
  The "No app found" message now says the file "neither starts nor creates" an app.

## Python 1.3.6 / aiwaf-rust 0.2.20 / Node.js 1.3.6 / WASM 0.2.16 / Java 1.4.0 — released

- **Release note:** publish aiwaf-rust 0.2.20 (`rust-v0.2.20`) before tagging `python-v1.3.6`:
  Python 1.3.6 requires `aiwaf-rust>=0.2.20`, whose native pipeline runs in monitor mode. Publish
  aiwaf-wasm 0.2.16 (`wasm-v0.2.16`) before npm 1.3.6, then run `npm install
  aiwaf-wasm@^0.2.16` in `js/` and commit the updated `package.json` and lockfile before tagging
  `js-v1.3.6`. Until 0.2.16 is on npm, the lockfile can't require it: `npm ci` in the WASM
  publish workflow would fail. Java 1.4.0 is on Maven Central.
- **Monitor mode runs the native pipeline:** with `AIWAF_PROFILE=monitor`, Django, Flask, FastAPI
  and Node.js fell back to the regular middleware. The Rust and WASM pipelines now run in monitor
  mode, logging what they would block (`would_block`) without blocking. Their rate and honeypot
  state live under separate monitor namespaces, so a monitored run never touches the live
  buckets, and Node.js caps how many would-be blocks it keeps. A setting the monitor profile
  filled in is not treated as one you chose.
- **WebSocket handshakes are checked, in every runtime:** the guards only checked messages, so
  a page on another site could open a socket to the app, and one client could hold open as many
  connections as it liked, unless the app or its proxy stopped them. Each guard now also checks
  the handshake before the app hears of the connection: its Origin
  (`AIWAF_WEBSOCKET_ALLOWED_ORIGINS`), an `authorize` hook the app passes, and connections per
  client address (`AIWAF_WEBSOCKET_MAX_CONNECTIONS_PER_IP`). Each is off until set, and monitor
  mode logs a refusal and lets the connection in. This covers ASGI `WebSocketGuard`,
  Flask-SocketIO's `guard_socketio`, Node.js `ws` (in `verifyClient`) and Socket.IO (in
  `allowRequest`), Spring's `AiwafWebSocketHandler`, and Jakarta's new
  `AiwafEndpoint.Handshake` configurator. Java reads `websocketAllowedOrigins` and
  `websocketMaxConnectionsPerIp` from the environment, `security` config, and Spring's
  `aiwaf.websocket.*` properties.
- **WebSocket message rate limits:** the size cap (`AIWAF_PAYLOAD_MAX_BYTES`) was the only
  bound on what a connection could send, so a client could send small messages as fast as it
  liked. `AIWAF_WEBSOCKET_MAX_MESSAGES` per `AIWAF_WEBSOCKET_MESSAGE_WINDOW_SECONDS` (default 10)
  now limits each connection, over a sliding window, in every guard. A client past it is closed
  with 1008 (`websocket_message_rate`). It's off until set and is its own setting, so turning
  message checks off doesn't turn it off.
- **Spring can refuse a handshake with 403:** `AiwafWebSocketHandler` closed a refused session
  with 1008 after the upgrade. `guarded.handshakeInterceptor(...)` refuses before the upgrade
  instead, for an origin not allowed, an `authorize` hook on the HTTP request, and an address at
  the connection limit.
- **Spring WebSocket messages sent in parts are checked whole:** `AiwafWebSocketHandler`
  checked each partial callback on its own, so an attack split across frames passed when the
  wrapped handler took partial messages. The wrapper now asks Spring for whole messages, and puts
  together any parts that still arrive, up to `requestBodyInspectionBytes`, as `AiwafEndpoint`
  does.
- **Express middleware mounted with `app.use(path, fn)` counts for its routes:** Node.js `init`
  now applies a mounted middleware's reads to every route under its mount path, and marks those
  routes incomplete when it can't read the middleware.
- **Django's legacy `AIWAF_SETTINGS["PATH_RULES"]` is honored** when `AIWAF_PATH_RULES` isn't set.
- **Node.js `init` loads apps more safely:** `listen()` stays recorded, not bound, until `init`
  finishes, so an app that starts listening after its startup awaits doesn't take a port. An
  exported function runs as an app factory only when it's anonymous, the default export, or
  named like one (`create…`, `build…`, `make…`), so an exported `main()` or `migrate()` isn't
  run.
- **Jakarta WebSocket sessions closed for a finding no longer end with 1006:** `AiwafEndpoint`
  waits for the session's sends in flight before closing, so the client gets the 1008 close
  frame.
- **Smaller fixes:** the isolation forest's Euler constant has its full precision in Rust and
  Node.js (scores change by about 1e-12, no retraining needed), and path manifests are written
  with the process umask applied.

## Python 1.3.5 / aiwaf-rust 0.2.19 / Node.js 1.3.5 / WASM 0.2.15 — published

- **Release note:** aiwaf-rust 0.2.18 and aiwaf-wasm 0.2.14 are published. Publish aiwaf-rust
  0.2.19 (`rust-v0.2.19`) before tagging `python-v1.3.5`: Python 1.3.5 requires
  `aiwaf-rust>=0.2.19`, the first engine that reads the renamed list files. npm 1.3.5 requires
  `aiwaf-wasm ^0.2.15`, so `js-v1.3.5` can follow `wasm-v0.2.15`.
- **Hapi's `request.payload` is read as the body:** Node.js `init` skipped it, so a Hapi handler
  that read `request.payload.sku` listed nothing, and one that handed the whole payload on was
  marked complete. Named payload reads are now inputs at the body location, and a payload used
  whole, or read as text, leaves the route incomplete unless a closed `validate.payload` schema
  names its keys.
- **A Django view that parses `request.body` and hands it on stays incomplete:** every Django and
  DRF class-based view let the framework answer "the body is used whole", so `data =
  json.loads(request.body)` passed on to a helper came out as an empty, complete list. The
  framework now answers that only when it defines the body itself, through a form class or
  serializer whose fields were read. Named reads from the parsed object (`data["sku"]`,
  `int(data.get("quantity"))`) are still the view's inputs.
- **Each method keeps its own inputs (Hapi, Nest, Koa, Django):** `init` attached a handler's
  reads to every method on its path when it couldn't tell which method the handler served, so a
  GET took a POST's body fields, and in Nest and Koa a later handler could leave an earlier
  method's reads out altogether (a Nest path with GET, POST and PATCH came out as PATCH's one
  field, marked complete). Hapi's `server.route({ method, path, handler })`, Nest controller
  methods, Koa router layers and Django class views' `get`/`post`/`patch` handlers now link to
  their own method. A Django class view's handler is read with the class's other methods (they
  share `self.request`), so its helpers still count for every method.
- **Types per method and location from the code, too:** `inputs_types_by_method` and
  `inputs_types_by_location` were only written from declared schemas. They now also come from
  what each method's code reads, in Express, Koa, Hapi, Nest, Next.js, Flask and Django: a GET's
  `parseInt(req.query.page)` keeps `page` an integer for GET when POST reads it as text, and an
  integer query `limit` next to a text body `limit` keeps each location's type. A declared type
  still wins, and a name read where the location isn't known (`req.param()`, `request.values`)
  or shared with every method (a hook, a declaration, a recording) isn't split.
- **`Boolean()`, `bool()` and `type=bool` no longer make an input boolean:** they accept any text
  (`Boolean('no')` is true), so a `bool` restriction blocked values the code handles. Declared
  booleans (a schema's, `ParseBoolPipe`, `isBoolean()`, a Pydantic or form field) still are.
- **Nested-array keys:** `inputs_nested` now has each element's keys, as `lines[]` (and deeper,
  `lines[].product`), from code that iterates a request array (`lines.map(line => line.sku)`,
  `for (const line of lines)`, `for line in data["lines"]`, comprehensions) when every use of the
  element reads a constant key; and from closed Joi and zod objects and arrays of them, nested
  Nest DTOs (`@ApiProperty({ type: [LineDto] })` or class-transformer's `@Type`), DRF nested and
  `many=True` serializers, marshmallow `Nested` and `List(Nested)` fields, and Spring DTOs with
  `List<LineDto>`, array or deeper DTO fields (Java read only one level before).
- **A handler that branches on the request's method gives each method its own reads:** a
  Next.js Pages API route, an Express `app.all`, or a Django or Flask function view that tests
  `req.method` / `request.method` (`if`/`else`, `switch`, `includes()`, `in (...)`, and guards that
  return early, through whole `else if` chains) now gives each listed method only the reads its
  branch can reach, with their types and locations. Reads before any branch are every method's.
- **AdonisJS:** controllers that destructure `{ request }` from the context are read, with
  `request.qs()` and `request.body()` as the query and body, `request.input()` and
  `request.only([...])` as named reads, and `all()`, `except()` and `raw()` leaving the route
  incomplete. Routes come from a router exported as the app (`router.toJSON()`), or from
  `node ace list:routes --json` given to `--routes`; each controller handler links to its own
  `Controller.method`, so two controllers' `index` methods each keep their own inputs. Class
  methods are now named `Class.method` in the audit's inputs, and a path served by several
  handlers records every view.
- **Sails:** `init` still never binds a port, but now runs a `listen()` callback and emits
  `listening` (with `address()` giving the port asked for), so an app or factory waiting on
  `sails.lift()` loads. Routes come from `sails.config.routes`: classic `UserController.find`
  and `{ controller, action }` targets link to the controller methods, actions2 actions give
  their declared, typed `inputs` (and what their `fn` reads from `this.req`), and inline handlers
  (`'GET /ping': fn`, `'/echo': { fn }`, routes given to `lift()`) are linked by their route.
  `req.allParams()` reads every parameter, so it leaves the route incomplete.
- **Jakarta Servlet raw JSON:** a raw body stays incomplete, and `@AiwafInputs` or
  `.aiwaf/inputs.json` still declares its contract. A body parsed with Jackson is now followed:
  `readValue(req.getReader(), Order.class)` gives the class's fields and nested keys, and
  `readTree(...)` into a local gives the keys every use of it reads (`node.get("qty").asInt()`).
  Any other use of the parsed tree stays a raw body read.
- **A declared type holds for its method and location:** Node.js `init` merged a path's declared
  locations after the later route had already replaced the earlier one, so Fastify's automatic
  HEAD route (and any second method) dropped GET's; a GET query boolean the handler read as text
  then came out as text at the query. Each method's declared locations now stay, and in both
  Node.js and Python a name the framework declares for a method is never overridden there by a
  code-read location type.
- **Allowlist and blocklist everywhere:** the CSV list files are now `allowlist.csv` and
  `blocklist.csv`. A data directory that still has `whitelist.csv` or `blacklist.csv` has them
  renamed the first time Python or the engine opens it; when both names exist, the current file
  is used and the earlier one is left alone. Run every process on a data directory at 1.3.4 or
  later, since an older one would start a fresh `blacklist.csv` beside the moved file. Entries
  imported from the earlier format are marked `legacy_blocklist` (and `legacy_blocklist_converted`),
  and `legacy_blacklist` rows written before still count as legacy in Python, Node.js and the
  CLIs. The Django model stays registered as `BlacklistEntry` (use the `BlocklistEntry` name in
  code): renaming the class would make `makemigrations --noinput` delete and recreate the model,
  dropping existing blocks in projects that keep their own migrations. Python and Node.js send `blocklist` and
  `soft_block_blocklist` to the engines instead of the earlier names. Every earlier name (modules,
  classes, functions, settings, CLI words) still works as an alias.
- **Python dependency floors raised:** `requests>=2.32.4` (was 2.30), `Django>=5.2` (was 5.0;
  5.0 and 5.1 no longer get security fixes), `fastapi>=0.116.1` (was 0.100) and
  `starlette>=0.47.2` (was 0.30), so a fresh install can't resolve to releases missing known
  security fixes. The FastAPI and Starlette floors are chosen to fit together. `pyproject.toml`
  and `setup.py` match.
- **`aiwaf-detect` finds the project's Django settings:** it read settings without setting
  Django up, so outside `manage.py` it always failed and told you to `pip install aiwaf[django]`
  even with Django installed. It now finds settings the way `aiwaf django init` does
  (`--settings`, then `DJANGO_SETTINGS_MODULE`, then the module `manage.py` names), sets Django
  up, and says which step failed: Django missing, settings not found, Django setup failing, or
  the trainer failing to load.
- **Fastify `$ref`s resolve in their own scope:** sibling plugins that reuse a schema `$id`
  for different schemas gave every route the last one (both routes the boolean, both complete).
  Each recorded route now keeps the plugin scope it was registered in (init's capture and the
  AIWAF plugin's `onRoute` hook both record `this`), and its `$ref`s resolve against that scope's
  `getSchemas()`, its own and its parents'. A route whose scope isn't known only takes an `$id`
  the source defines once; otherwise the reference stays unresolved and the route incomplete.
- **FastAPI aliases in `Annotated`:** the static reader takes a parameter's wire key from
  `Annotated[str, Body(embed=True, alias="limit")]` (and `Query`, `Form`, `Path`), as it already
  did from a default `= Body(alias=...)`, so the argument name `body` no longer joins `limit` in
  a complete list.
- **Fastify named hooks in a plugin's scope:** a route's `preHandler: readTenant` (or route
  middleware) defined inside the plugin callback, as a function or a `const` arrow, is now found
  and read for that route alone; a sibling route doesn't inherit its reads. A route whose
  schema still allows other keys stays incomplete.
- **Hook names resolve as JavaScript does:** a named hook or route middleware resolves to its
  nearest lexical binding (the plugin callback's own function, then an enclosing one), and to a
  module function only when nothing closer binds the name. A plugin-local `readTenant` read the
  module-level one of the same name instead. A local binding the reader can't follow (a
  parameter, a `require()`, a destructured option) leaves the route incomplete.
- **Hook names resolve through block scopes:** a hook declared inside a `{}` block (or a `switch`
  case, a loop or a `catch`) is that block's alone, so a route outside it reads the outer hook of
  the same name and a route inside it reads the block's. A hook declared in a block was
  mistaken for a same-named outer one, giving a wrong list marked complete. A name the reader
  can't settle (a loop or `catch` variable, a `let` or block-level `var`, a function declared in
  a block that sloppy code lets leak out) leaves the route incomplete. A `const`, `let` or
  `class` in an unrelated block doesn't, since it can't be seen outside that block.
- **FastAPI optional body models:** `body: Optional[Filters] = None` saved the argument name
  `body` as a request key and lost the model's own fields; the model is read through
  `Optional` and `Annotated` now.
- **Route-local dependencies and hooks are followed:** a FastAPI route dependency that takes the
  request (`dependencies=[Depends(current_tenant)]`) is read from its source like a view, and
  what it reads (`tenant`) goes to the routes using it; one whose reads aren't all known keeps
  the `dependency` reason. A Fastify route's own `preHandler`, `onRequest`, `preParsing`,
  `preValidation` or `preSerialization` hooks, inline, in an array or by name, are read for that
  route alone; one that can't be read keeps the `middleware` reason.
- **Handlers a factory makes are linked:** a handler returned by a factory
  (`def make_export(fmt): def export(...)`, `function makeExport(format) { return async function
  exportReport(...) }`) is linked to its routes when the source defines its name once, even when
  several routes share it, so they're audited and complete. A handler nothing names, as a
  lambda, keeps `unread_view`.
- **Query and body types apart:** a name sent in both locations with different types (a
  query `limit` that's an integer, a JSON `limit` that's text) keeps each location's type in the
  new `inputs_types_by_location`, and the engines (aiwaf-rust, aiwaf-wasm, Java) check each value
  against its own location's type, then its method's, then the route's. FastAPI's query and
  body parameters, Fastify and Hapi `querystring`/`body` schemas, and Spring's `@RequestBody`
  fields (and `@RequestParam` next to a JSON body) give the locations. A Fastify schema naming
  a field in both parts kept the last part's type; it now merges.
- **Deeper nested keys:** closed JSON Schemas and Pydantic models give nested keys by path,
  `"customer.address": ["city", "zip"]` and `"lines[]": ["qty", "sku"]` for each item of a list,
  up to four levels, and the engines check them (six levels, 256 items). Open objects are left
  alone. An input used whole through a built-in (`lines.length`, `tags.map(...)`) is no longer
  read as a nested key.
- **Fastify routes before the plugin, by capture:** `init` adds an `onRoute` hook to each
  Fastify instance as the app creates it, before its own routes, so every route's options,
  schemas imported from other modules included, are read as registered. A schema the source
  passes but can't spell out, with no capture (a `--routes` list), leaves the route incomplete
  (`external_class`) rather than silently untyped.
- **Exact request keys:** the static reader takes a Pydantic field's alias
  (`Field(alias="eventId")`, `validation_alias`, string `AliasChoices`), and its attribute name
  only under `populate_by_name`, so `event_id` no longer joins `eventId` in a complete list. An
  alias generator, or an alias it can't read, leaves the model to the live app's list.
- **Reads before the handler:** FastAPI routes added with `include_router(router,
  dependencies=[...])` include what those dependencies read, as `tenant`; a Fastify request
  hook (`addHook('preHandler', ...)` and `onRequest`, `preParsing`, `preValidation`) adds its
  reads to every route, since the app doesn't say which routes a hook's scope holds.
- **Atomic manifest writes:** Python, npm and Java write the manifest to a temporary file beside
  it and replace the old one only after the write succeeds, keeping its permissions; a failed
  write (a full disk, a value JSON can't hold) leaves the old manifest intact.
- **Engine check:** `init` warns when the installed aiwaf-rust or aiwaf-wasm can't check an
  entry it wrote (per-method or per-location types, deeper nested keys), by the engine's new
  `method_types`, `location_types` and `nested_paths` features (`NativeCSVPipeline.supports`,
  and aiwaf-wasm's new `supports_feature`).
- **Per-method input types:** where methods on one path type a name differently (GET's text
  `mode`, POST's integer `mode`), the manifest keeps the type they agree on in `inputs` (text)
  and each method's own in the new `inputs_types_by_method` (`{"POST": {"mode": "int"}}`).
  aiwaf-rust, aiwaf-wasm and Java check a method's own type for its requests, so POST keeps its
  integer check while GET's text passes; HEAD reads GET's. Engines before aiwaf-rust 0.2.18 and
  aiwaf-wasm 0.2.14 ignore the entry. All three `init`s write it from the framework's types for
  each handler (FastAPI and Pydantic, Fastify and Hapi schemas, Nest pipes and DTOs, Spring).

- **Routes `init` missed:**
  - FastAPI routes added with `include_router()`, which FastAPI keeps as one entry and resolves
    while serving, and routes of apps attached with `mount()`, nested mounts included, all under
    their prefixes. Only top-level `@app` routes were saved.
  - An Express router mounted at several prefixes (`app.use(['/account', '/me'], router)`), in
    Express 4 (one pattern with `|`) and Express 5 (one matcher per path). The router was skipped.
  - Fastify routes registered before the AIWAF plugin, which its `onRoute` hook never sees: they
    now come from Fastify's own route table, with the plugin's records kept for the rest.
- **A failed audit no longer replaces a manifest:** a missing audit source (`--source` in Python
  and npm, `--audit-source` in Java) or a scan that fails now stops `init` with exit status 1,
  writing nothing. Python and npm warned and carried on; Java wrote the manifest first, so it
  replaced a working one with one missing its typed and per-method inputs, and exited 0. Java
  now audits before writing, as Python and npm do.
- **An audit that reads no files is no audit:** an audit source holding no Python, JavaScript or
  Java files left lists marked complete, as if every route had been checked for risky calls. It
  now counts as `--no-audit`, with a warning: types are saved and checked, no list is complete,
  and no `injection_audit` is saved.
- **npm audit crash on inputs named like object properties:** a handler (or a helper it
  calls) reading `body.constructor` or `body.toString` crashed the audit with "is not
  iterable". The audit used to log that as skipped and save no findings or inputs; now that a
  failed scan stops `init`, it surfaced, and those names are ordinary keys.
- **Complete only when the audit read the route:** a route whose handler code the audit never
  read was still marked complete when its framework's list was complete on its own (FastAPI's
  parameters, a declaration), as when `--source` pointed at a folder of unrelated files. It now
  keeps its inputs and types but isn't complete (`unread_view`), in Python, npm and Java. A
  framework list that isn't complete on its own, as a Fastify schema, is now kept for such a
  route too, where it was dropped. A handler counts as read when it's defined in the audited
  source, even when it reads nothing itself (a generic Django class-based view, a Nest
  controller method taking only a DTO): the audit report now carries the functions, classes
  and methods each file defines (`definitions`), which `aiwaf audit`'s own output leaves out.
- **Fastify routes before the plugin keep their schemas:** their schemas now come from the
  source, statically, from `app.post('/x', { schema }, handler)` and `app.route({ url, method,
  schema, handler })`, including a schema held in a constant in the same file. A route
  registered before the plugin lost its declared integer, which became `text`.
- **Fastify routes sharing a prefix:** reading a live Fastify app's route table dropped routes
  whose paths share a prefix (`/early` and `/early-order`), because Fastify prints those as a
  tree even with `commonPrefix: false`. Paths are now rebuilt from the tree.
- **Fastify `route({ url, handler })` handlers are audited:** the npm audit only linked route
  objects with Hapi's `path`, so these handlers' reads and risks weren't tied to their routes.
- **A type stays with the methods that declare it:** a GET whose query `ref` is any text and a
  POST whose body types `ref` as an integer on the same path saved `ref` as `int`, so a valid
  GET was a type mismatch. The engine keeps one type per name for every method, so a name read
  with different types by different methods is now `text` (the methods' name lists still
  differ). Handlers sharing a path combined their framework lists by letting the last one's type
  win (Python and npm), and a framework type overrode the code's reading on methods it wasn't
  declared for (all three).
- **Fastify routes with several methods on one path:** each method's handler and schema now
  come from the source on their own. The route table lists `/orders (GET, POST)` on one line,
  and both methods took GET's, so POST's inputs were missing from a list marked complete.
- **Pydantic names:** a field is listed under every key Pydantic accepts for it: its
  `validation_alias` (a string, each of `AliasChoices`, an `AliasPath`'s first key, as text),
  else its alias, and its own name too under `populate_by_name` or `validate_by_name`. A
  complete list missing an accepted name made strict inputs reject a valid request.
- **A text body read whole is no field (npm):** `request.body.length`, or a string method
  called on the body (`body.trim()`, `body.split(...)`), was saved as a JSON field named
  `length` or `trim` in a complete list. It's now a raw read (`raw_body`).
- **Fastify `$ref` schemas:** a schema referring to a shared one (`fastify.addSchema`) is
  resolved from the live app's `getSchemas()` and the source's literal `addSchema` calls, as
  `id#`, `id#/pointer` and local `#/definitions/x` references; it was an unknown schema
  (`external_class`).
- **Nested keys from Fastify, Hapi and other JSON Schemas:** an object property that lists its
  own properties and allows no others saves them as `inputs_nested`, as FastAPI's Pydantic
  models and the code reading already did. Keys are checked one level down, not inside lists.
- **Named Fastify handlers keep their method:** the audit links a named handler
  (`fastify.delete('/plans', removePlan)`) to its route by name, and took its method from the
  route's record of which method each named handler serves, which only Express routes had. A
  route list's named handler now records its methods too (Fastify, Koa, Hapi, Next and
  `--routes` lists), so a DELETE-only boolean `force`, or POST-only `dryRun` and `weeks`, keep
  their types and each method its own names.
- **Route-inventory tests** compare `init`'s routes with what each framework reports or serves:
  FastAPI's OpenAPI paths for each mounted app, a real request to every Express route, and
  Fastify's `hasRoute()`.

## Python 1.3.3 / Node.js 1.3.3 (released) / Java 1.4.0 (prepared)

- **Release note:** no engine changes. Python 1.3.2, npm 1.3.2, aiwaf-rust 0.2.17 and
  aiwaf-wasm 0.2.13 are published, so `python-v1.3.3` and `js-v1.3.3` can be tagged now.
  Python still requires `aiwaf-rust>=0.2.17`. npm now requires `aiwaf-wasm ^0.2.13` (was
  ^0.2.11, which let an install keep 0.2.11 and lose 1.3.2's per-method lists and nested keys),
  and the lockfile pins the published 0.2.13. Java 1.4.0 isn't on Maven Central yet; it also
  carries the Java `init` fixes below.
- **Declared types hold:** a type the framework validates now wins over the handler's own
  untyped read of the same name. A Fastify route whose JSON Schema types `quantity` as an
  integer saved it as `text` when the handler read `const { quantity } = request.body`, so its
  integer rule was never enforced. The same holds for Hapi schemas, Nest pipes and DTOs, and in
  Python for FastAPI and Pydantic types.
- **`--no-audit` keeps typed inputs:** with `--no-audit`, or when the source scan fails,
  `init` (Python, npm and Java) dropped every input, including framework-declared ones and
  `.aiwaf/inputs.json`. They are saved now, with their types, which are checked. No list is
  marked complete without the audit (the new reason `not_audited`): a complete list with no
  saved risks tells the engine the route reaches no risky call, so strict inputs and the
  relaxed SQL rules for typed routes still need the audit.
- **Koa and Nest JSON routes:** Koa handlers setting `ctx.body = { ... }` and Nest controller
  methods were classified as pages with an unknown category. Koa's assignment is now a JSON
  signal, controller method source is parsed, and Nest routes are JSON unless they use
  `@Render`, `@Redirect`, `@Sse`, or `@Res()` / `@Next()` without passthrough. A `--routes`
  entry can say `"response_type": "json"` itself.
- **Later casts give types (Python and npm):** a read kept in a variable and cast later, as
  Django's `page = request.GET.get("page")` then `int(page)`, or `size = int(size)` in a `try`,
  is typed from the cast; so are Express's `const { limit } = req.query` then `Number(limit)`
  and `parseInt(page || '1', 10)`. It stays text when the variable is also used another way, is
  cast to two types, or is cast only under an `if`.
- **Java `init`, the same fixes:** it no longer writes a manifest with no routes (`--source`,
  `--app` and `--class` alike), which replaced a working manifest with an empty one and still
  exited 0. Failures now exit non-zero: 1 when it finds no routes or can't load the class or
  folder, and 2 for a usage error; before, `--source` and `--class` errors and the usage text
  all exited 0. A class it can't find is named as such ("Controller class not found: ..."),
  where the message was the bare class name.
- **Java live `init` keeps per-method lists:** `--app` and `--class` saved one list for every
  method on a path, so strict inputs let a POST send `page`, a name only the GET handler reads;
  `--source` split them. Each live handler's framework names are now claimed by the methods it
  serves, giving the same `inputs_by_method`. A type Spring binds (`@RequestParam int page`)
  also holds over the code's untyped read of the same name.
- **Java later parse:** `String raw = request.getParameter("n")` followed by
  `Integer.parseInt(raw)` saves `n` as int, as Python and npm now do for later casts. It stays
  text when the local is used any other way (null and `isEmpty()` checks aside).
- **Java `init --app` uses a free port:** Spring Boot's web server started on the app's
  configured port, so `init` failed while the app, or anything else, held it. It now passes
  `--server.port=0` unless the arguments set a port. `SpringPathManifest.launchAndDiscover`
  reads the routes without writing a manifest.
- **npm `aiwaf init`:** loads the app and writes the manifest from the routes it registers, as
  Python's init does. It finds the app as package.json's main, or `app.js`, `server.js` or
  `index.js` (also under `src/` and `dist/`), or `--app <file>`, with `--export <name>` for a
  named export or a factory. Servers the app starts don't bind a port while it loads, which is
  also how an app that only calls `app.listen()` is found. It reads Express (with mounted
  routers), Fastify, Hapi, Nest and Koa with `@koa/router` or `koa-router`, from CommonJS, ES
  modules, or TypeScript Node can run. Before, `init` was an unknown command.
- **No empty manifests:** `aiwaf init` (Python and npm, including `aiwaf fastapi init`, the
  Flask CLI and Django's `manage.py aiwaf init`) and npm `aiwaf manifest` write nothing and exit
  with an error when they find no routes. npm `manifest` without `--routes` used to report
  success with 0 routes, which turned off route-specific protection without saying so and
  replaced any manifest already there. Without `--routes` it now loads the app as `init` does.
- **Route lists keep API detection:** a `--routes` JSON list carries no handlers, so routes such
  as `POST /orders` answering with `res.json()` were classified as pages unless under `/api/`.
  Their handlers now come from the source (`app.post('/orders', handler)`,
  `router.route('/x').get(...)`, including routers mounted under a prefix), giving the same API,
  form and request-body signals as the live app.
- **Fastify routes from a live app:** the manifest found none, because Fastify's default
  `printRoutes()` output is a prefix tree. It now reads one full path per line, with methods.
- **Handlers returning an object** (`async () => ({ ok: true })`, as Fastify, Hapi and Nest
  handlers do) count as JSON responses.
- **Python: nested Pydantic bodies:** a FastAPI body model field typed as another model, as
  `customer: Customer`, now saves that model's declared fields as `inputs_nested`
  (`{"customer": ["email", "name"]}`), so strict inputs checks keys inside it. FastAPI parses
  the body into the model, which drops undeclared keys, so these lists stand even where reading
  the code found only the whole field. A model that allows undeclared fields gets no list.

## Python 1.3.2 / aiwaf-rust 0.2.17 / Node.js 1.3.2 / WASM 0.2.13 / Java 1.4.0 — released

- **Release note:** Python 1.3.1, npm 1.3.1, aiwaf-rust 0.2.16 and aiwaf-wasm 0.2.12 are
  published. Publish aiwaf-rust 0.2.17 (`rust-v0.2.17`) before Python 1.3.2, which requires
  `aiwaf-rust>=0.2.17`, and aiwaf-wasm 0.2.13 (`wasm-v0.2.13`) before npm 1.3.2, then update
  `js/package-lock.json` to it (`^0.2.11` already allows it). With an older engine, per-method
  lists, nested keys and multipart names aren't checked, and setting `AIWAF_STRICT_INPUTS_EXEMPT`
  turns strict inputs off with a warning rather than checking the exempt paths. Java 1.4.0 isn't
  on Maven Central yet, so it carries the Java changes listed under 1.3.1 and 1.3.0 too.
- `init` accuracy, measured with a benchmark of seven apps with known inputs (Django + DRF,
  Flask, FastAPI, Express, NestJS, Fastify, Spring): name recall from 88.6% to 100%, routes
  called complete correctly from 42 to all 52 that can be, and none wrongly called complete
  (was 5). The fixes:
  - A path several handlers serve (GET and POST views, two controller methods) takes every
    handler's inputs, not only the last one's (Python and Java); a handler whose code isn't
    found makes the list incomplete (`unread_view`).
  - Express routers mounted with `app.use('/prefix', router)` are found, nested and with
    parameters, in Express 4 and 5.
  - A FastAPI `dict` or `Any` body, and `express.raw()` or `express.text()` before a handler,
    make the route incomplete instead of listing a field named `body` or `length`.
  - A query or body container passed to a project helper, as `parse_filters(request.args)` or
    `readAddress(req.body)`, is followed into it.
  - Path parameters aren't listed as query or body inputs; Flask's `request.files` names are;
    `request.get_json(silent=True) or {}` and loops over constant keys are read; Fastify's route
    options object isn't counted as middleware; and handlers that read nothing get an empty,
    complete list.
- Strict inputs check each method's own list. When different handlers serve a path's methods,
  `init` saves `inputs_by_method` (Python, Node.js and Java): each method takes the names its
  handler's code, its framework schema or its OpenAPI operation reads, plus every name nothing
  ties to one method (declarations, recordings). The engines take the request's method
  (`review_method` in aiwaf-rust and aiwaf-wasm, an overload in Java); HEAD uses GET's list, and
  an engine without it checks the whole list. In the init benchmark, names a method accepts
  without reading them went from 34 to 0, with no method's list missing a name it reads.
- Strict inputs check multipart form field names (a file part by its field name), and keys
  inside object-valued inputs when `init` knows them all (`inputs_nested`, from code that reads
  only constant keys inside them, or Java body classes' nested classes): `user.role` in a JSON
  object or a form's `user[role]`. `AIWAF_STRICT_INPUTS_EXEMPT` lists path prefixes it skips
  (`aiwaf.strict-inputs-exempt`, `security.strict_inputs_exempt`, Node.js
  `strictInputsExempt`). Shared cases cover all three engines.
- Node.js handlers passed by name (`app.get('/x', list)`) get their own method's list, from the
  methods Express routed them for; and names read off a raw body (`express.raw()`) aren't listed.
- Python reads request schemas from a view's own decorators' closures, as `@validate(Body)`:
  pydantic models, marshmallow schemas, DRF serializers and forms.
- The Java recorder records the application's own whole reads of the request
  (`getParameterMap`, `getParameterNames`, the body stream or reader) as `*`, telling them from
  Spring's binding reads by the calling code.

## Python 1.3.1 / aiwaf-rust 0.2.16 / Node.js 1.3.1 / WASM 0.2.12 — released

- **Release note:** Python 1.3.0, npm 1.3.0 and aiwaf-rust 0.2.15 are published; this release
  adds the route input work below. aiwaf-rust and aiwaf-wasm are unchanged, so Python 1.3.1
  still requires `aiwaf-rust>=0.2.15` and npm `aiwaf-wasm ^0.2.11`. Java 1.4.0 (not yet on
  Maven Central) also carries the Java changes listed under 1.3.0.
- **Strict inputs** (`AIWAF_STRICT_INPUTS`, off by default), in aiwaf-rust 0.2.16, aiwaf-wasm
  0.2.12 and Java: on a route whose saved input list is complete, a query or body name it never
  reads is `schema_unexpected_input`, logged in `AIWAF_ROUTE_SCHEMA_MODE=monitor` and blocked in
  `enforce`. CSRF tokens, `utm_*`, `fbclid`, `gclid`, `msclkid` and `_` are always allowed;
  `AIWAF_STRICT_INPUTS_ALLOW` adds names. Hosts pass it in the manifest the engine gets
  (`strict_inputs`), so older engines ignore it, and AIWAF warns and leaves it off with them.
  Shared cases: `strict_cases` in `tests/fixtures/route_schema_cases.json`.
- Recording turns on from AIWAF itself with `AIWAF_RECORD_INPUTS`: Flask's and FastAPI's
  `AIWAF(app)`, the Node.js middleware (from where it hands the request on, so its own reads
  aren't counted), Spring Boot (`aiwaf.record-inputs`, a filter registered last) and Django
  (aiwaf's app adds `DjangoInputRecorder` last to `MIDDLEWARE`).
- Route input lists (`init`) say why they're incomplete, follow imports, and take more sources,
  in Python, Node.js and Java:
  - `inputs_incomplete` lists each reason with its code, detail, file and line, and init's
    summary counts them: `helper`, `container_whole`, `dynamic_key`, `raw_body`, `class_view`,
    `dependency`, `external_class`, `model_fields`, `middleware` (Node.js) and `observed`.
  - Forms, serializers, models, zod schemas, helpers and constants are followed into the
    project's other files through imports (Python and Node.js), and the request into static
    methods of other classes (Java).
  - The framework is asked what it reads: Django generic views, DRF views, FastAPI's resolved
    parameters and dependencies, and Spring handler methods and body classes by reflection.
    Python reads the fields of classes the code reading couldn't from already-imported modules.
    Node.js reads Fastify route schemas, Hapi `validate` schemas (Joi), and NestJS `@Query()`
    and `@Body()` parameters, pipes and DTO classes (class-validator or `@nestjs/swagger`
    metadata) from the live app, and celebrate and express-validator middleware on Express
    routes. The Fastify plugin now records routes registered after it, with their schemas, as
    `fastify.aiwafRoutes`.
  - Node.js NestJS manifests are built from the controllers' metadata, with Nest's own route path
    rules (global prefix exclusions, `RouterModule` paths, URI versioning), and Express route
    extraction reads Express 5's `app.router` as well as Express 4's `app._router`; before, a
    live Nest 11 (Express 5) app produced no routes.
  - Express routes with middleware are classified by their last function, the handler, not the
    first middleware.
  - Node.js reads zod 3 and zod 4 schemas at runtime (Fastify route schemas, nestjs-zod DTOs),
    and `aiwaf.inputs()` takes a zod or Joi schema or a DTO class as well as a name map.
  - Node.js source reading understands validators written on the route: express-validator
    (`query`, `body`, `check`, `param`, `header`, `cookie`, `checkSchema`, `checkExact`) and
    celebrate. `checkExact`, or celebrate closing both query and body, makes the route complete.
  - Node.js dev dependencies: zod, celebrate, express-validator and nestjs-zod, so these readers
    are tested against the real libraries.
  - Node.js source reading also recognizes validators called through a namespace import
    (`ev.body('x')`, `ev.checkExact([...])`), an object on `this`, or a function's result.
  - Node.js reads a validation middleware's zod or Joi schema from its closure, through the
    inspector while the manifest is built, as for `validate(schema, 'query')`.
  - Django views read webargs arguments too (any webargs parser).
  - Node.js reads route middleware the project defines (`app.post('/x', checkBody, handler)`)
    from source like the handler, instead of giving it a `middleware` reason.
  - Python reads webargs `@use_args`/`@use_kwargs` and flask-smorest `@blp.arguments` on Flask
    views, from the live app (each decorator layer's schema, location and unknown setting) and
    from source (dict argmaps and marshmallow Schema classes, with `data_key`, `dump_only` and
    `Meta.unknown`). Query and body arguments that both RAISE on unknown names make the route
    complete. webargs and flask-smorest join the CI test installs.
  - Declarations: `@aiwaf.inputs(...)` (Python), `aiwaf.inputs({...})(handler)` (Node.js),
    `@AiwafInputs` (Java), or `.aiwaf/inputs.json`. OpenAPI specs with `AIWAF_OPENAPI_SPEC`.
  - Recorders for tests and staging, on only with `AIWAF_RECORD_INPUTS`: Django middleware,
    Flask, ASGI (FastAPI and Starlette), Express and a servlet filter. They record the names
    handlers read to `.aiwaf/observed_inputs.jsonl`, which init adds; a name the analysis
    missed makes the route incomplete.

## Python 1.3.0 / aiwaf-rust 0.2.15 / Node.js 1.3.0 / WASM 0.2.11 — released

- **Release note:** aiwaf-rust 0.2.14 and aiwaf-wasm 0.2.11 are published and carry the
  checks below. npm `aiwaf` requires `aiwaf-wasm ^0.2.11` (was ^0.2.9), with the lockfile
  pinning the published 0.2.11. Publish aiwaf-rust 0.2.15 (`rust-v0.2.15`) before tagging
  `python-v1.3.0`, which requires `aiwaf-rust>=0.2.15`; `js-v1.3.0` and `java-v1.4.0` don't
  depend on it.
- **aiwaf-rust 0.2.15** moves from PyO3 0.21 to 0.29.3. 0.21 isn't affected by
  GHSA-36hh-v3qg-5jq4 (the out-of-bounds read in list and tuple iterators' `nth` arrived in
  0.24, and aiwaf-rust never calls it on them), but scanners flag every PyO3 before 0.29. The
  Python API is unchanged; the training CSV reader holds its reader in a `Mutex`, because PyO3
  classes must now be thread-safe.
- The README describes attacks in words instead of quoting working payloads (reverse shells,
  JNDI lookups, webshell and PHP calls, XML entities and similar). npm refused every publish of
  aiwaf 1.3.0 with a bare 403 after these were added, and malware scanners flag them; aiwaf-wasm,
  whose registry entry doesn't carry the README text, published normally.
- Dependency alerts: Java pins `org.json` 20260719 (Jedis 7.5.3 brings 20251224, with
  CVE-2026-59171) and tests with AssertJ 3.27.7; Rust locks `rand` 0.8.6. The unused root
  `requirements.txt` and `tests/flask/requirements.txt`, frozen copies of a development
  environment that scanners read as production pins, are removed: installs use the ranges in
  `pyproject.toml`.
- Node.js loads without `sqlite3`'s native binary, which npm 12 doesn't build unless the app
  approves its install script: `require('aiwaf')` used to fail with knex's "npm install sqlite3"
  hint. The database now connects on first use, the stores keep their data in CSV files under
  `logs/storage`, and one warning names the fix (`npm approve-scripts sqlite3 && npm rebuild
  sqlite3`).
- Node.js finds `aiwaf-wasm` wherever npm installed it: the fallback loaders and the version
  check for the native pipeline used to look only in aiwaf's own `node_modules`, so they missed
  a copy hoisted to the app's `node_modules`.
- **Java 1.4.0** also brings `AIWAF_PROFILE` and the route checks for the new operations from
  the 1.2.6 release below: Java 1.3.9 wasn't published.
- Remote code execution (Python, Node.js and Java, regular and native): the payload check
  finds Log4Shell lookups (with nested `${lower:j}` forms), Shellshock, serialized Java, pickle,
  PHP, .NET and node-serialize objects, unsafe YAML tags, OGNL and SpEL that reach a process,
  Spring4Shell's `class.module.classLoader`, template sandbox escapes, reverse shells and PHP
  code, in every request value, path segment and header, including `User-Agent` and `Accept`.
  It also finds deserialization gadgets (Fastjson and Jackson `@type`, XStream, `XMLDecoder`),
  EL, Thymeleaf, Ruby ERB, Twig, Smarty, Velocity and Mako escapes, JSP, ASP and PHP webshell
  code, uploads named as server scripts (`filename="shell.php"`), and commands only an attack
  sends (`; cat /etc/passwd`, `${IFS}`, `certutil -urlcache`, `regsvr32 /i:`, PowerShell
  download cradles). Each value is checked again with escapes, HTML entities, fullwidth and
  invisible characters undone, and as base64. It follows `AIWAF_SQL_INJECTION_MODE`. Java's
  rules are generated from aiwaf-rust's by `scripts/sync_rce_rules.py`, and a test fails when
  they differ. The shared cases in `tests/fixtures/rce_cases.json` include ordinary text that
  must never match.
- Remote code execution, harder to slip past: each field of a query string or form body is
  checked on its own, so a serialized object in one field (`data=rO0AB...`, a PHP `O:8:...`
  object, `%AC%ED%00%05...`) is found; raw binary Java, pickle, .NET and Ruby objects are
  found in Python and Node.js bodies, which were read as text with those bytes lost; gzip
  bodies are read inflated, and one that inflates past
  `AIWAF_PAYLOAD_MAX_BYTES` is refused with `413`; and `__proto__` and
  `constructor.prototype` keys are blocked as `rce_prototype_pollution` in every engine.
- Command injection: `rce_command_injection` blocks probe and timing commands chained onto the
  end of a value, as scanners send them (`x;id`, `|whoami`, `&& uname -a`, `; sleep 5`,
  ``test`id` ``, `$(sleep 5)`), on every route. Ordinary text such as `name; id` and Markdown's
  `` `id` `` passes; the shared cases include both.
- WebSocket messages are checked like request bodies: `WebSocketGuard` ASGI middleware for
  FastAPI, Starlette and Django Channels, `inspect_message` in Python; `guardWebSocketServer`
  (ws), `guardSocketIo` and `inspectMessage` in Node.js; `AiwafMessageCore.check` in Java. A
  message with a finding closes the socket with 1008. Flask-SocketIO: `guard_socketio` and
  `@aiwaf_message()`. Java: `AiwafWebSocketHandler` for Spring WebSocket and `AiwafEndpoint` for
  Jakarta WebSocket (`spring-websocket` and the Jakarta WebSocket API are `provided`).
- Route schemas from `init` (Python, Node.js and Java): the audit saves what each route reads
  from the query and body, with types (`int`, `float`, `bool`, `uuid`, `text`) from conversions,
  type hints, Pydantic, Django forms, DRF serializers, zod, Spring parameters and DTOs, and
  whether that list is complete. Requests are reviewed against it: a typed input sent with
  another type is `schema_type_mismatch`, and an `sql_function`, `sql_comment` or
  `sql_breakout_numeric` finding that comes only from inputs the schema clears (typed inputs,
  text that reaches no operation, inputs the route never reads) is cleared. Quote breakouts and
  remote code execution rules still block everywhere. Findings from the URL path are reviewed
  by the route's parameters. `AIWAF_ROUTE_SCHEMA_MODE` is `monitor` by default, which only logs;
  `enforce` acts on it. The native Python and Node.js pipelines review in the engine too, and the
  Node.js native `inspectPayload()` reviews its findings. The request is followed into helpers in
  the same file or class, and keys held in constants are known, in all three audits.
- Multipart bodies are found about ten times faster (a 60 KB upload in about 18 µs, from 189 µs).
- Multipart forms are checked (Python, Node.js and Java, regular and native), by their first
  `AIWAF_PAYLOAD_MAX_BYTES`: part headers (`filename="shell.php"`), field names, text fields
  as any other value, and uploaded files for binary serialized objects and PHP, JSP and ASP
  code. Large uploads still reach the app whole. Node.js reads the start of an unparsed
  multipart body and puts it back; Java reads the container's parts, and a servlet with no
  multipart config still gets the raw upload unread. Checked in embedded Tomcat 11, Jetty 12 and
  Undertow 2.3 in the tests.
- Deflate bodies are read inflated like gzip ones, and Node.js reads `br`. Python and Node.js
  refuse an inspectable body in an encoding they can't read with `413`, as the native
  pipeline did. Java inflates gzip and deflate bodies for the check when
  `allowCompressedRequestBodies` is on.
- Base64 is unwrapped up to three layers deep, including base64 of gzip or deflate.
- Every header is checked: the check no longer stops after 64. More than 256 headers, or 256
  cookies, is refused with `413` instead of being checked in part.
- Faster payload checks (aiwaf-rust, aiwaf-wasm and Java): a value with none of the characters
  any remote code execution rule needs skips those rules, after a single byte scan; a whole
  JSON or XML document is checked for them only when it has a marker of an attack in its shape,
  such as `@type`; and a plain word, number, email or identifier skips the SQL tokenizer and is
  checked only for SQL-only names such as `tempdb`. In release-build timings, a typical JSON
  body takes about 25 µs to check, from 37 µs, and a typical query string about 11 µs, from
  19 µs; values with spaces, quotes or operators still get the full tokenizer.
- Injection audit: more sinks that run code. Python `importlib.import_module` and `__import__`,
  `os.exec*` and `os.spawn*`, Jinja `from_string`, and `jsonpickle`, `cloudpickle`, `joblib`,
  `torch.load` and `pandas.read_pickle`; Node.js dynamic `require()` and `import()`, string
  timers, `new vm.Script`, eval workers, `execFile` and `fork`, and `v8.deserialize`; Java JNDI
  `lookup` (not `java:` names), `Class.forName`, Groovy, MVEL, OGNL, EL expressions, Velocity,
  XStream and `SerializationUtils.deserialize`.


## Python 1.2.6 / aiwaf-rust 0.2.13 / Node.js 1.2.5 / WASM 0.2.10 — released

- `AIWAF_PROFILE` (Python, Node.js and Java): `balanced` keeps every default; `strict` halves
  the rate and flood limits and turns on UUID scoring, header validation and the method policy
  where the runtime has them as settings; `monitor` is a dry run that logs "AIWAF monitor: would
  block ..." and blocks nothing, adding no IP to the blocklist. Settings given explicitly win.
  Monitor runs the regular middleware: the automatic native pipeline stays off, and a native
  pipeline chosen explicitly refuses to start.
- Route checks for the new operations (aiwaf-rust 0.2.13, aiwaf-wasm 0.2.10 and Java): routes
  whose input reaches HTML output, a redirect, an LDAP filter, an XPath query, an XML parser, a
  regular expression or an object key are checked for markup and script URLs, off-site redirect
  tricks (`//host`, `user@host`, `javascript:`), filter and quote breaks, `<!DOCTYPE`, nested
  quantifiers and `__proto__`. Plain absolute URLs pass the redirect rule, since the site's own
  host isn't known there.

## Python 1.2.5 / Node.js 1.2.4 / Java 1.3.8 — released

- **Release note:** these need no new engine: Python requires `aiwaf-rust>=0.2.12` and npm
  `aiwaf` `aiwaf-wasm ^0.2.9`, both already published. npm `aiwaf` 1.2.3 was staged but never
  released, and npm doesn't reuse a version, so npm `aiwaf` 1.2.4 ships the Node.js changes of
  this section and the next.
- Python requires `aiwaf-rust>=0.2.12` (was 0.2.11), and npm `aiwaf` `aiwaf-wasm ^0.2.9`
  (was ^0.2.8), so the features of the previous section that needed the newer engines (the
  Django logger between other middleware, Node.js user-agent lists) work after an install
  instead of falling back to the regular middleware. Node.js picks the native pipeline by
  default with aiwaf-wasm 0.2.9 or newer.
- Injection audit (Python, Node.js and Java): input is now followed through a helper's return value,
  into a list, set or map filled in a loop (`append`, `add`, `push` and similar), and into
  functions imported from other project files, through relative imports and `require()`. A
  finding in another file names the handler's file in `entry_file`, which `--manifest` and
  `init` use to link it to the route. Route values already parsed as numbers or UUIDs no longer
  count as input: Python parameters typed `int`, `float`, `bool`, `UUID` and similar (also
  inside `Optional`, `Annotated` or a union with `None`), Flask `<int:…>`, `<float:…>` and
  `<uuid:…>` converters, and NestJS `ParseIntPipe`, `ParseFloatPipe`, `ParseBoolPipe` and
  `ParseUUIDPipe`. Java follows calls into other scanned classes through field, parameter and
  local variable types, static calls, and an interface or base class with one implementation, and
  no longer counts Spring parameters typed as numbers, booleans, dates or UUIDs (also inside
  `Optional`, `List` or `Set`, or as arrays) as input. Java findings gained `entryFile()`; the
  old seven-field `Finding` constructor still works.
- Injection audit: method calls on instances of the project's classes are followed into the
  class, in all three languages: values built with `new`/a constructor, typed variables,
  parameters and fields (NestJS constructor injection, FastAPI `Depends(Service)`, Spring fields),
  and, in Java, other calls' return types and `var`. Java follows every implementation of an
  interface, up to five. Node.js follows `tsconfig.json` or `jsconfig.json` `paths` and `baseUrl`
  (with `extends`) and packages in the scanned folder, by their `package.json` `exports`, `module`
  or `main`. A call that runs one of the project's own methods is no longer also guessed to be a
  database or file call from its name, as `this.users.find(id)` was.
- Injection audit, measured: `scripts/audit_benchmark.py` scores an audit report on an OWASP
  Benchmark checkout. Before this release the Java audit scored +3.0 and the Python audit +4.0
  on OWASP's scale (0 is guessing); both now score +100 on every injection category, with no
  false alarms (1,572 Java and 677 Python cases). The benchmarks are small synthetic cases, so
  this isn't proof of the same on real applications.
- Injection audit, more operations (Python, Node.js and Java): `xss`, `redirect`, `ldap`,
  `xpath`, `xxe` (only with external entities turned on) and `redos`, and `prototype`
  pollution in Node.js. Header injection isn't reported: Node.js, Werkzeug, Django and servlet
  containers reject newlines in header values.
- Injection audit, fewer false alarms: checks that return or throw when a value fails
  (`isalnum()`, regex tests, allowlists, `url_has_allowed_host_and_scheme`, `'..'` checks)
  make it safe; encoders are safe only for what they encode for (`html.escape` and
  `encodeForHTML` for HTML, `shlex.quote` for shells, `path.basename` for paths), where some
  stopped every finding before; conditions and switches on values known before running, dict
  and object keys, and list positions are followed. A call into the project's own method isn't
  also guessed to be a database call from its name.
- Injection audit, more input: GraphQL resolvers (Graphene, Strawberry, Ariadne, Apollo-style
  resolver maps, NestJS `@Args`, TypeGraphQL, Spring `@Argument`, DGS `@InputArgument`), tRPC
  `input`, Next.js server actions, Fetch API requests (`request.json()`, `formData()`,
  `searchParams`), Spring WebFlux, and WebSocket messages (ws, Socket.IO, FastAPI, Channels,
  Flask-SocketIO, `@MessageMapping`, `@OnMessage`). Input is followed through callbacks
  (`.then()`, `.map()`, Java lambdas), objects that keep it in fields, values middleware keeps
  on the request or `flask.g`, request and session attributes, `with open(...)`, `pathlib`
  paths, `StringIO`, Base64 and `file:` URIs.
- Injection audit, CI: `--format sarif` (SARIF 2.1.0 with stable fingerprints),
  `--baseline report.json` to report only new findings, and `aiwaf: ignore` or
  `aiwaf: ignore[sql]` comments. A helper called with the same input from many routes is
  walked once: a 400-route test project with 512 shared database calls each takes 0.7 s in
  Node.js, 1.1 s in Python (12.7 s before) and 1.7 s in Java.
- Fix (Node.js audit): a project with very many findings no longer overflows the call stack.
- Tests: `python aiwaf_test.py` runs the Java suite with Maven too, and `--java-only` runs it
  alone. `--no-java` skips it on machines without a JDK 17+ and Maven. The monorepo CI workflow
  sets up Java 17 and runs on changes under `java/`.

## Python 1.2.4 / aiwaf-rust 0.2.12 / Node.js 1.2.3 / WASM 0.2.9 — prepared release

- **Release note:** Python 1.2.3, aiwaf-rust 0.2.11 and aiwaf-wasm 0.2.8 are published; npm
  `aiwaf` 1.2.3 isn't yet, so it ships the Node.js changes of both sections. Python 1.2.4 still
  needs only aiwaf-rust 0.2.11, and npm `aiwaf` only aiwaf-wasm 0.2.8: the features below that
  need the newer engines fall back to the regular middleware without them.
- **Fix (FastAPI, regular and native):** load the trained JSON model configured by
  `ai_anomaly.model_path` (or `AIWAF_MODEL_PATH`) at middleware startup. Missing or invalid
  artifacts log a warning and leave model scoring disabled. Route discovery now uses the
  application router, including mounted and parameterized paths, for keyword protections
  and regular anomaly history checks.
- Django: the regular logger middleware may be listed between other AIWAF middleware and still
  run beside the native pipeline (with aiwaf-rust 0.2.12, whose request context now names the
  stage that blocked). It logs what it logged beside the regular chain: not the blocks of
  stages listed before it, and, for a block decided after the response by such a stage, the
  response it saw. Native UUID blocks are now returned from `process_view`, where the regular
  UUID check returns them, so other middleware's request hooks run first, as before, and a
  logger listed anywhere records them.
- FastAPI: beside the native pipeline, requests are logged by a plain ASGI version of the
  regular logging middleware, which writes the same files and lines without Starlette's
  BaseHTTPMiddleware. In local benchmarks, AIWAF's own cost on a native FastAPI request with
  request logging fell from about 0.38 ms to 0.22 ms (0.12 ms without logging), against about
  1.7 ms for the regular middleware.
- **Fix (Node.js, regular and native):** restore default login prefixes for the relaxed
  login form timing threshold. Explicit `AIWAF_LOGIN_PATH_PREFIXES: []` still disables them.
- Node.js: `AIWAF_SUSPICIOUS_USER_AGENTS` and `AIWAF_LEGITIMATE_BOTS` are matched in JavaScript,
  by the adapter, and the engine takes the verdict (with aiwaf-wasm 0.2.9; with 0.2.8, an app
  with its own lists keeps the regular middleware). Patterns with any
  flags, and JavaScript-only syntax such as lookbehind, now carry over.

## Python 1.2.3 / aiwaf-rust 0.2.11 / Node.js 1.2.3 / WASM 0.2.8 / Java 1.3.7 — prepared release

- **Upgrade order:** publish aiwaf-rust 0.2.11 and aiwaf-wasm 0.2.8 before Python 1.2.3 and
  Node.js 1.2.3, which require them. Node.js runs the native pipeline automatically only with
  aiwaf-wasm 0.2.8 or later; with an older one it keeps the regular middleware and says why.

- Flask and FastAPI: when the regular middleware runs as the native pipeline (or with
  `from_settings`), honeypot timing is kept in the process's memory, as their regular honeypot
  middleware keeps it, instead of in a CSV file rewritten on every GET. In local benchmarks,
  AIWAF's own cost on a Flask request fell from about 0.26 ms to 0.18 ms. A native profile that
  sets `honeypot_backend` itself is unchanged.
- Python's CSV stores no longer check that every CSV file exists before each read: the check
  runs again when the data directory changes, and at least once a second. With a new client on
  every request, a native Flask request fell from about 0.73 ms to 0.59 ms, and the regular
  middleware got faster too.
- **Fix (Node.js):** ten store methods (geo, exemptions, dynamic keywords, model and request log)
  returned their database query without awaiting it, so a database error skipped the CSV
  fallback and escaped. They now await it and fall back as intended.
- Node.js's request log without a database no longer reads the whole log for each logged
  request (to find the next id) or each recent-history check: it reads only the end of the
  file. On a 50,000-row log, a logged request's write fell from about 44 ms to 0.2 ms.
- Node.js builds route plans once per path and route markers, and compiles wildcard path rules,
  route patterns and the UUID route prefix once, instead of on every request. The UUID route
  prefix is now matched as literal text: a `.` in it no longer matches any character.
- Node.js's native pipeline reports a request log it can't write once, not on every request.
- **Java:** CSV and file storage read their file again only when it changed (by inode, change
  time, modification time and size), instead of on every read, and reads take a shared lock,
  so readers in different processes don't wait for each other. A blocklist read on a
  5,000-entry CSV store fell from about 1.9 ms to 45 µs; changes from other processes and
  outside edits are still seen. A store read that fails is logged once and read as nothing
  found, as in the native pipelines, instead of failing the request.
- Python's native Django pipeline does less work per request. In local benchmarks AIWAF's own
  cost per request fell from about 0.20 ms to 0.13 ms, against about 3.1 ms for the regular
  middleware.
  - With Django's `LocMemCache` (exactly that class, not a subclass), honeypot timing and rate
    counts use the engine's own memory instead of a Django cache call per request. Both keep
    values in the process only; a process that builds more than one native middleware now
    counts per middleware rather than per process. Since the cache isn't called, a
    `LocMemCache` with ignored errors no longer keeps the regular middleware. Shared caches
    such as Redis or Memcached are still used as before.
  - Route plans from path rules and view decorators are computed once per path and view, in a
    bounded cache; route checks still inspect every request.
  - URL resolution is cached per URLconf, active language and path, in a bounded cache.
- **Fix (Node.js):** an app with geo blocking that ran as the native pipeline automatically
  stopped blocking by country, because nothing told the native pipeline which country a
  request came from. It now looks countries up where the regular geo check finds them: the
  MMDB database, then the `x-country-code` header, cached per address. `AIWAF_GEO_MMDB_PATH`,
  `AIWAF_GEO_CACHE_SECONDS` and `AIWAF_GEO_CACHE_PREFIX` carry over. An app's `geoResolver` is
  used as the regular check uses it, and may be asynchronous: the request waits for it.
- **Fix (Django):** the regular anomaly middleware saves each request to `RequestLog`, which
  `aiwaf train` reads when there is no access log, and drops its model until there are
  `AIWAF_MIN_AI_LOGS` logs. As the native pipeline, neither happened: requests weren't saved,
  and the model was used at once. The native pipeline now saves the same rows when
  `AIWAF_ACCESS_LOG` names no log with requests in it to train from, and the model is carried
  over only when the regular middleware would use it. Saving a row is a database write per
  request: in a local load test on SQLite, native Django handled about 340 requests a second
  per worker with it, against about 100 for the regular middleware.
- **Fix (Django and Node.js):** the regular header check also ran aiwaf-rust's or aiwaf-wasm's
  check, which capped the User-Agent at 500 characters whatever `AIWAF_MAX_USER_AGENT_LENGTH`
  allowed. It now uses the app's cap, with aiwaf-rust 0.2.11 or aiwaf-wasm 0.2.8; older builds
  keep 500.
- Python: if the native pipeline is chosen automatically and can't start, the regular
  middleware runs instead, with a warning on `aiwaf.native`, as in Node.js. Before, the error
  stopped Django, Flask or FastAPI from starting. A native pipeline set up explicitly still
  raises its error.
- Python and Node.js say why an app runs the regular middleware and not the native pipeline:
  the settings that don't carry over, or the aiwaf-rust or aiwaf-wasm that is missing or too
  old. It's logged once, at info level on `aiwaf.native` (Python) or with `console.info`
  (Node.js), and not for an app that turned the native pipeline off itself.
- Python: more settings no longer keep an app on the regular middleware.
  - Settings only `aiwaf train` and the other commands read, such as `AIWAF_AI_CONTAMINATION`,
    `AIWAF_MIN_TRAIN_LOGS` and the `AIWAF_RUST_*` and `AIWAF_PYTHON_*` training options.
  - `AIWAF_GEOIP_DB_PATH`, `AIWAF_GEO_CACHE_SECONDS` and `AIWAF_GEO_CACHE_PREFIX`, which the
    native adapters read as the regular geo middleware does. Django's native middleware read a
    fixed cache prefix and lifetime before.
  - Django: `AIWAF_ACCESS_LOG`, `AIWAF_MIN_AI_LOGS`, `AIWAF_DISABLE_AI` and the `AIWAF_MODEL_*`
    settings, which decide the model the regular middleware uses; that model is handed over.
    Also `AIWAF_LOG_FORMAT` and `AIWAF_LOG_LEVEL`, which Django's middleware doesn't read.
  - Flask: `AIWAF_ACCESS_LOG`. With `AIWAF_LOG_FORMAT` set (JSON, CSV or combined), the
    regular logging middleware writes `access.log`, `error.log` and `aiwaf.log` beside the
    native pipeline, in that format, instead of the native request log.
  - FastAPI: `logging_middleware.log_dir`.
  - `AIWAF_RUST_REQUEST_ENGINE`, since the native pipeline always checks requests in Rust.
- More settings carry over to the native pipeline, so they no longer keep an app on the
  regular middleware:
  - Django: `AIWAF_MAX_HEADER_BYTES`, `AIWAF_MAX_HEADER_COUNT`, `AIWAF_MAX_USER_AGENT_LENGTH`
    and `AIWAF_MAX_ACCEPT_LENGTH` (with aiwaf-rust 0.2.11). Flask's regular middleware doesn't
    read them, so they don't change Flask's native pipeline either.
  - Django and Flask: `AIWAF_WINDOW_SECONDS`, the anomaly window, and
    `AIWAF_ALLOWED_PATH_KEYWORDS`. The native keyword checks now skip the same words the
    regular ones do: the app's route words, its allowed and exempt keywords, and the regular
    defaults. Before, the native pipeline used a shorter built-in list.
  - Django and Flask: extended block info (`AIWAF_BLOCKLIST_STORE_EXTENDED_INFO` and its header
    limits and redactions; Flask's `AIWAF_CAPTURE_EXTENDED_REQUEST_INFO` and
    `AIWAF_EXTENDED_REQUEST_INFO_*`). A native block records the request's headers in the
    regular blocklist, as the regular middleware does.
  - FastAPI: `logging_middleware.log_format`. With JSON or CSV, the regular logging middleware
    writes `access.log` beside the native pipeline, as Flask now does.
  - Node.js: `AIWAF_LOGIN_PATH_PREFIXES`, `AIWAF_MAX_HEADER_BYTES`, `AIWAF_MAX_HEADER_COUNT`,
    `AIWAF_MAX_USER_AGENT_LENGTH`, `AIWAF_MAX_ACCEPT_LENGTH` and `AIWAF_BLOCKED_USER_AGENTS`
    (with aiwaf-wasm 0.2.8). The native header check now also blocks the regular default
    scanners (sqlmap, nikto, acunetix, nmap and masscan) and counts header bytes as Node.js
    sends the names.
- **Fix (Node.js):** the native header check followed the Python rules, so it answered
  differently from the regular Node.js middleware even with default options. The regular check
  applies the header combinations whatever is required, treats an empty User-Agent as
  suspicious, lets a legitimate bot skip the rest, skips static files, counts the protocol as a
  header, and then runs aiwaf-wasm's own check; with `AIWAF_HEADER_VALIDATION` off it still runs
  aiwaf-wasm's User-Agent check. The native pipeline now does exactly the same (with aiwaf-wasm
  0.2.8). In side-by-side tests the two pipelines answer the same across ten header cases in
  four configurations, and at the exact header byte and count limits.
- Node.js: the rest of the regular options carry over to the native pipeline (with aiwaf-wasm
  0.2.8), so none of them keeps an app on the regular middleware:
  - `AIWAF_EXEMPT_KEYWORDS` and `AIWAF_ALLOWED_PATH_KEYWORDS`, checked as the regular keyword
    check does: an allowed fragment in the path skips keyword blocks, and the first matching
    keyword blocks unless it's exempt.
  - `AIWAF_POST_ONLY_SUFFIXES`, with the method policy, and `AIWAF_REQUIRED_HEADERS` per method.
  - Models kept in the model store (`AIWAF_MODEL_STORAGE` "db" or "cache", and its fallback and
    cache settings), read when the native pipeline starts. A stored model in the older format
    keeps the regular middleware, with a warning.
  - Request logging (`AIWAF_MIDDLEWARE_LOGGING` with `AIWAF_MIDDLEWARE_LOG_PATH`, `_LOG_CSV`,
    `_LOG_CSV_PATH` and `_LOG_DB`): the regular request logger runs beside the native pipeline
    and writes the same JSONL, CSV and database logs, blocks included.
  - `AIWAF_SUSPICIOUS_USER_AGENTS` and `AIWAF_LEGITIMATE_BOTS`, as pattern strings or RegExps
    with no flag but `i`. A RegExp with other flags keeps the regular middleware.
  - Extended block info (`AIWAF_CAPTURE_EXTENDED_REQUEST_INFO`,
    `AIWAF_EXTENDED_INFO_MAX_HEADERS`, `AIWAF_EXTENDED_INFO_MAX_VALUE_LENGTH`): a native block
    records the same request info in the regular blocklist.
  - `AIWAF_MIN_AI_LOGS`: the model is used only when there are that many recent logs at
    startup, as in the regular anomaly check.
  - The native pipeline's `countryLookup` option may now return a promise.
- Node.js: the automatic switch to the native pipeline now needs aiwaf-wasm 0.2.8, which can
  answer exactly as the regular middleware. With an older aiwaf-wasm the app keeps the regular
  middleware, with a warning to upgrade, instead of running native with the older header rules.
  A native pipeline set up explicitly still runs on an older aiwaf-wasm when it uses none of
  the new options.
- Django: with `AIWAF_MIDDLEWARE_LOGGING`, the regular logger middleware runs beside the native
  pipeline and writes the same CSV log and `RequestLog` rows, when it's listed before or after
  every other AIWAF middleware. Listed between them, the app keeps the regular middleware.
- **Fix (Python):** side-by-side tests now send the same requests through the regular
  middleware and the native pipeline in Django, Flask and FastAPI, and compare every response:
  header checks in several configurations, keywords and SQL injection, rate limits, honeypot
  timing, UUID tampering and path exemptions. They found two differences, now fixed (with
  aiwaf-rust 0.2.11):
  - Django's and FastAPI's regular header checks skip static files (`.css`, `.js`, `/static/`
    and the like); the native pipeline checked them.
  - FastAPI's regular header check also flags a bare `Mozilla/5.0` User-Agent.
  With an older aiwaf-rust, an app with the header check keeps the regular middleware.
- **Fix:** side-by-side tests now also compare keyword learning, the anomaly model, geo blocking
  and request logs, and found these differences, now fixed:
  - Keyword learning from 404 probes followed one native rule; each regular middleware has its
    own. The native pipeline now learns by Django's, Flask's, FastAPI's or Node.js's rule
    (with aiwaf-rust 0.2.11 and aiwaf-wasm 0.2.8), never learning the words that rule skips.
    With an older engine, an app with the anomaly stage keeps the regular middleware.
  - Django's and Flask's regular keyword checks skip paths under the app's own route prefixes;
    FastAPI's skips its default legitimate words. The native pipeline now does too.
  - Node.js: a keyword learned by this process applies to the next request, as the regular
    middleware's in-memory counts make it, instead of after the store write and its cache.
  - Node.js: anomaly detection runs the regular check itself, after the other stages, as the
    regular middleware does: its features, model (any format, from the file or the model
    store), log minimum and request-log history. Before, the native pipeline judged recent
    behavior from its own history and blocked scans the regular middleware let through.
  - Django: geo blocking applies only with `AIWAF_GEO_BLOCK_ENABLED` and an allow or block list
    of the app's own, as in the regular middleware.
  - FastAPI: the native pipeline set up storage again when the app built its middleware,
    emptying in-memory stores of anything added after `AIWAF(app)`.
  - FastAPI: requests are logged by the regular logging middleware beside the native pipeline,
    so requests AIWAF blocked aren't logged, as before.
- **Fix (Flask):** when the anomaly model blocked a request after its view ran, the regular
  middleware returned a `(body, 403)` tuple from `after_request`, which Flask can't send, so the
  request failed with a 500. It now answers 403.
- Python: `AIWAF_REQUIRED_HEADERS` given per method (a dict with `DEFAULT`) carries over to the
  native pipeline in Django and Flask, with aiwaf-rust 0.2.11.
- aiwaf-rust 0.2.11 and aiwaf-wasm 0.2.8: the header check takes the app's caps and blocked
  user agents (`header_max_bytes`, `header_max_count`, `header_max_user_agent`,
  `header_max_accept`, `blocked_user_agents`). aiwaf-wasm also takes `login_prefixes`,
  `header_bytes_without_prefix`, `exempt_keywords`, `allowed_path_keywords`,
  `post_only_suffixes`, `required_headers_by_method` and `header_policy` ("python", "node" or
  "node_ua", with `header_skip_extensions`, `header_skip_paths` and `header_wasm_check`).
  aiwaf-rust also takes `required_headers_by_method`, `header_skip_extensions`,
  `header_skip_paths` and `extra_suspicious_user_agents`. `supports()` reports each of them. The native pipeline also no longer creates `rate_buckets.csv`
  unless rate limits are counted in it (`rate_backend` "csv").
- In local benchmarks, AIWAF's own cost on a FastAPI request is about 0.13 ms as the native
  pipeline, against about 1.7 ms for the regular middleware. With 1, 4 and 8 Django worker
  processes sharing one data directory and database, the native pipeline handled about 2,100
  requests a second per worker at every size, without errors.

## Python 1.2.2 / aiwaf-rust 0.2.10 / Node.js 1.2.2 — prepared release

- **Fix (aiwaf-rust 0.2.10):** the native pipeline's startup check of its request log read the
  whole file into memory, and kept it cached for the life of the worker, just to compare the
  header row. Logs only grow, so a long-running site could need gigabytes per worker, or be
  killed on a host with a memory limit. It now reads only the header. A request log that can't
  be written, as on a full disk, no longer turns every response into a 500: the failure is
  logged once on `aiwaf.native` and requests carry on.
- **Fix:** Python's native pipeline handles store failures like Node.js's: a failed blocklist,
  exemption, keyword or country read is logged and read as not blocked, not exempt or nothing
  learned, so a database outage doesn't turn every request into an error. A failed exemption
  read now matches the regular middleware, which fails open. A block or keyword that can't be
  written is logged instead of failing a response that was already decided, and the worker
  still remembers its own block.
- **Fix:** the switch to the native pipeline checks that its data directory can be created and
  written. With model storage, the regular middleware writes no files, so a site whose working
  directory isn't writable (the default `aiwaf_data` is relative to it) failed to start after
  the switch. It now stays on the regular middleware and says why.
- **Fix (Node.js):** when `aiwaf(options)` chose the native pipeline automatically and it then
  couldn't start (an unreadable model file, say), the first request awaited the failed startup,
  and Express 4 left that as an unhandled rejection, which ends the Node.js process. The
  automatic switch now falls back to the regular middleware with a warning. A native pipeline
  chosen explicitly passes its startup error to `next(error)` for each request instead of
  crashing, and the engine's startup errors are now `Error`s with a message instead of strings.
- **Fix (Node.js, regular middleware):** an error inside `aiwaf(options)`, such as a store
  failing during a database outage, became an unhandled rejection, which ends the Node.js
  process, and left the request hanging. The middleware now passes it to `next(error)`.
  Blocklist and recent-request reads fail open with one warning per kind, as exemption checks
  already did; with the default `AIWAF_RATE_CACHE_FAILURE_MODE = 'closed'` the rate limiter
  still answers 503 when its storage fails, and `'open'` lets requests through. A block that
  can't be written is reported and the request is still denied.
- **Fix (Node.js, regular middleware):** a catch-all `*` route, as in `app.all('*', ...)`, made
  the anomaly stage build an invalid pattern and throw on every request, which ended the
  process. Route paths are now matched as Express matches them: `:name` is one segment
  (route parameters were never matched before, so `/users/:id` didn't recognise `/users/5`),
  `*` matches anything, other characters are literal, and arrays and RegExp routes work.
- Request handling was compared with the regular middleware in Django, Flask and FastAPI,
  with hundreds of malformed requests (invalid encodings, NUL bytes, oversized headers and
  query strings, broken bodies) and failing stores, lookups and disks, and in Express over raw
  sockets; the native pipeline now errors in no case where the regular middleware doesn't.

- **Fix:** a site whose rate limits put a limit above the flood threshold failed to start on
  1.2.0 and 1.2.1 when the regular middleware switched to the native pipeline, with
  `ValueError: Invalid RATE_LIMIT for path rule`. A common case was a path rule raising `MAX`
  above the default flood threshold of 40, such as `{"PREFIX": "/", "RATE_LIMIT": {"MAX": 100}}`.
  The regular rate limiter flood-blocks above the flood threshold before such a limit is reached,
  so the native pipelines in Python and Node.js now treat that limit as the threshold, blocking
  at the same point, for path rules and for the profile. The settings converters report it as
  carried, so it no longer keeps an app on the regular middleware. A rule window under one
  second or a negative limit is still refused at startup.
- **Fix:** other settings the regular middleware accepts could also stop a site that switched
  to the native pipeline. The settings converters now check every value against what the
  native engines take, and the switch only happens when all of them start natively:
  - Values are normalized as the regular middleware reads them: `AIWAF_SQL_INJECTION_MODE`,
    `AIWAF_INJECTION_RISK_MODE` and the rate key mode in any case (`"BLOCK"`, `"IP"`); in
    Node.js, a fractional `MAX_REQ` or header score, a negative minimum form time, and
    comma-separated keyword or country lists.
  - Values native can't represent are reported and keep the regular middleware: windows under
    one second (or not positive in Node.js), negative or zero limits, a UUID threshold of 0,
    negative weights or times, an out-of-range `AIWAF_PAYLOAD_MAX_BYTES`, an invalid
    path-rule `RATE_LIMIT`, and a path rule that isn't a dictionary.
  - Django: with the honeypot middleware listed, a `DummyCache` or a cache set to ignore errors
    keeps the regular middleware, which runs with either; native honeypot timing can't.
  - Node.js: options the converter can't read keep the regular middleware instead of failing.
  Tests now try hundreds of edge values and combinations and require every one reported
  without differences to start natively.

## Python 1.2.1 / Node.js 1.2.1 — prepared release

- Flask's `AIWAF_USE_CSV` carries over to the native pipeline. It was reported as a setting
  with no native equivalent, so a Flask app that set it stayed on the regular middleware.
  The native pipeline uses Flask's own stores, which follow it; without store support, only
  `AIWAF_USE_CSV = False` (database storage) is reported as a difference.
- npm `aiwaf` declares `aiwaf-wasm ^0.2.7`. The published 1.2.0 still declared `^0.2.6`,
  which resolves to 0.2.7 on a fresh install but lets a lockfile keep 0.2.6.

## Python 1.2.0 / aiwaf-rust 0.2.9 / Node.js 1.2.0 / WASM 0.2.7 — prepared release

- The native pipelines read their stores less. Python reads only what the request's stages
  use (nothing on routes where path rules turn them off, and only the exemption for an
  exempt request), and caches blocklist and exemption answers per IP and path for
  `store_cache_seconds` (default 5), as it already cached keywords and countries. Node.js
  does the same with `storeCacheSeconds`, and its anomaly stage now sees stored blocks. A block
  or exemption made elsewhere can take that long to apply; this worker's own blocks apply
  at once. `store_cache_seconds: 0` turns the caching off. In a local benchmark with
  repeat clients, AIWAF's own cost per request fell from about 1.1 ms to 0.2 ms on Django
  with the ORM, against about 3.2 ms for the regular middleware.
- **Behavior change:** Node.js's `aiwaf(options)` runs the native pipeline by default when
  the installed `aiwaf-wasm` is 0.2.7 or newer and every option carries over exactly.
  Otherwise it runs the regular middleware as before. It logs a line when it picks the
  native pipeline, and `AIWAF_NATIVE_PIPELINE: false` (or the environment variable) keeps
  the regular middleware. For this, the native pipeline now resolves client addresses
  through `AIWAF_TRUSTED_PROXIES` as the regular middleware does (`trustedProxies`), and
  loads a model saved by `aiwaf train` (`modelFile`). The sample model shipped in the
  package isn't used natively.
- **Behavior change:** Python's regular setup runs as the native pipeline by default when
  the installed `aiwaf-rust` has every native feature (0.2.9 or newer) and every
  setting carries over exactly. In Django the regular classes in `MIDDLEWARE` run as one
  native middleware at the place of the last of them; in Flask and FastAPI, `AIWAF(app)`
  installs the native pipeline with the stages its plan would register. Request logs go
  to `aiwaf_native_access.csv` in the regular log directory, which the Flask and FastAPI
  trainers read, and a loaded aiwaf-rust model carries over. AIWAF logs a line when it
  switches. `AIWAF_NATIVE_PIPELINE = False` (Django settings, Flask config, or the
  environment variable) or `native_pipeline=False` (Flask and FastAPI `AIWAF`) keeps the
  regular middleware. With aiwaf-rust 0.2.8 nothing switches.
- Python's `aiwaf init` now prints the native setup for the detected framework, with the
  conversion report for the project's settings and whether it switches automatically;
  `--no-native` skips it. Django's native middleware now applies `AIWAF_SETTINGS`, the
  legacy nested settings, before reading the flat ones, as the regular middleware does.
  FastAPI's converter now carries `storage.data_dir` (`AIWAF_DATA_DIR`), and logs where
  the trainer reads instead of reporting logging as changed.
- Node.js's `aiwaf.native()` no longer rejects uploads. Unparsed bodies are handled as
  in Python: multipart, binary and other bodies that aren't JSON, form or XML pass
  through unread, so upload middleware after AIWAF gets the whole stream. An unparsed
  JSON, form or XML body is read up to `max_bytes`, inspected and put back on the stream,
  so AIWAF can be mounted before the app's body parsers. Previously any unparsed body
  was refused with 413. This works with the published `aiwaf-wasm` 0.2.6.
- Rust-owned pipelines can share rate limits across workers. Redis (or another shared
  counter) records each request atomically and returns the window's count; aiwaf-rust and
  aiwaf-wasm still decide throttle and flood from it, including path-rule limits. Python
  takes `rate_backend: "redis"` with `rate_redis_url`, `"django_cache"` in Django, or
  `rate_counter=` with `rate_backend: "counter"`. Node.js's `aiwaf.native()` takes
  `rateCounter`, with `aiwaf.redisRateCounter(client)` for node-redis or ioredis, and
  `rateFailureMode`. Both use the same script and keys. A failing counter answers 503, as
  the regular limiter does. `from_settings` carries each framework's Redis rate settings and
  Node's `cache` option over. It needs `aiwaf-rust` 0.2.9 and `aiwaf-wasm` 0.2.7; older
  builds refuse a counter at startup, and `from_settings` keeps per-worker counts and says so.
- Node.js's `aiwaf.native()` can use Node's regular stores instead of its own CSV files.
  `stores: 'regular'` reads blocks, IP and path exemptions, learned keywords (past
  `dynamicTopN`, as in the regular middleware) and blocked countries from the regular
  blocklist, exemption, keyword and geo stores, from the database when configured, and
  writes new blocks and learned keywords back. `stores` also takes any object with the six
  store methods, sync or async. `from_settings` turns this on. Facts are read before the
  engine decides, with keywords and countries cached for `storeCacheSeconds`; a failing
  store read is reported and fails open, and writes run after the response. It needs
  `aiwaf-wasm` 0.2.7. With 0.2.6, `stores` fails at startup and `from_settings` keeps the
  native CSV files with a warning.
- The Python Rust-owned pipeline can use the app's own stores instead of its CSV files.
  `"store": "django"`, `"flask"` or `"fastapi"` uses that framework's regular stores, following
  its storage settings, so blocks, exemptions and learned keywords are shared with the regular
  middleware and its management commands. Through them Flask's `*.css`-style path exemptions
  and FastAPI's private-range IP exemptions work natively too. `"from_settings"` turns this on.
  Elsewhere `CSVPipeline(stores=...)` takes any object with the six store methods. The
  adapter reads the facts a decision needs before it, caching keywords and countries for
  `store_cache_seconds`, and writes the engine's blocks and keywords after it; the decision
  itself stays in aiwaf-rust. It needs `aiwaf-rust` 0.2.9. With 0.2.8, `"from_settings"`
  keeps the native CSV files and says so, and an explicit store fails at startup.
- UUID checks in the Rust-owned pipelines match the regular middleware. Node.js's
  `aiwaf.native()` takes `uuidResolver(uid, req)`, sync or async: a well-formed UUID under
  `uuid_prefix` whose record doesn't exist is blocked with `uuid_not_found`, and a failing
  resolver lets the request through. Django's native middleware now checks the route's
  `uuid` URL parameter, as the regular UUID middleware does, instead of only `?uuid=`. The
  Node.js settings converter carries `uuidResolver` and `uuidRoutePrefix` over. Both need
  `aiwaf-rust` 0.2.9 and `aiwaf-wasm` 0.2.7; older builds refuse `uuidResolver` at startup,
  and Django logs once that route UUIDs aren't checked.
- The Rust-owned pipelines can start from the settings the regular middleware already
  uses: `AIWAF_CSV_PIPELINE = "from_settings"` in Django, `NativeAIWAF(app, "from_settings")`
  in Flask, `NativeAIWAFMiddleware(app, config="from_settings")` in FastAPI (from its
  `AIWAFConfig`), and `aiwaf({ ..., AIWAF_NATIVE_PIPELINE: 'from_settings' })` in Node.js.
  Settings are read with the regular middleware's own defaults, which differ from the
  native ones in places (Django's login exemptions, Node's 60-second rate windows and
  disabled header validation), and a startup report lists every setting that didn't carry
  over exactly and why. `native_config()`, `native_config_fastapi()` and
  `aiwaf.nativeOptionsFromSettings()` return the converted options and report on their own.
- The Rust-owned request pipelines support `sql_mode: "monitor"`. SQL findings, including
  over-size bodies, are logged without blocking, as in the regular middleware: on the
  `aiwaf.payload` logger in Python, and as `{event: 'aiwaf.payload', rule, mode}` through
  the new `logger` option in Node.js, where `inspectPayload` and `inspectBody` return `null`
  for a monitored finding. It needs `aiwaf-rust` 0.2.9 and `aiwaf-wasm` 0.2.7; older
  builds fail at startup with an upgrade message.
- The Rust-owned request pipelines now support path rules and the route manifest. In
  Python (`NativeAIWAF`, `NativeAIWAFMiddleware`, `AIWAF_CSV_PIPELINE`) the new adapter keys
  are `path_rules`, `manifest_path` and `injection_risk_mode`; in Node.js (`aiwaf.native()`)
  they're `pathRules`, `manifestPath` and `injectionRiskMode`. `DISABLE` turns stages off for
  a prefix, `RATE_LIMIT` replaces the rate limits there, and the route-specific checks saved
  by `init` now run in Python's native pipeline too, as they already did in Node's. Python's
  native pipeline now reads `.aiwaf/paths.json` by default, as the regular middleware does,
  so an existing manifest with saved risks turns those checks on. `RATE_LIMIT` and Python's
  route checks need `aiwaf-rust` 0.2.9 and `aiwaf-wasm` 0.2.7; with the published
  0.2.8 and 0.2.6 they fail at startup with an upgrade message, and everything else works.

## Python 1.1.9 / aiwaf-rust 0.2.8 / Node.js 1.1.6 / WASM 0.2.6 / Java 1.3.6 — prepared release

- **Security:** Python and Node.js no longer let a client choose its own address with
  `X-Forwarded-For`, which could evade blocks and rate limits or match `AIWAF_EXEMPT_IPS`.
  Forwarded headers now count only from a trusted peer and are walked from the right.
  **Upgrade check:** proxies connecting from public addresses must be added to the new
  `AIWAF_TRUSTED_PROXIES` setting, or all visitors will appear as the proxy. Proxies on
  loopback and private networks are trusted by default. AIWAF logs a warning naming an
  untrusted peer that sends these headers, and behind Cloudflare
  `AIWAF_TRUSTED_PROXIES=default,cloudflare` is enough.
  `CF-Connecting-IP` and `Forwarded`-style fallbacks are no longer read for the client IP.
- **Security:** Java stops reading `X-Forwarded-For` at a malformed entry instead of
  skipping it, so entries left of it can't be taken as the client address. It then
  falls back to `X-Real-IP` or the peer address.
- **Security:** Node.js dependency updates for advisories published since 1.1.5:
  `body-parser` 1.20.9 and `express` 4.22.3 (denial of service through trailing bytes
  after a compressed body), `qs` 6.17.1, and `glob` 14.0.6. `npm audit --omit=dev`
  reports no vulnerabilities. Releases now fail on any known vulnerability in packages
  users install, and on high-severity ones in test-only packages; Jest's `deepmerge`
  has a low-severity advisory with no fixed version yet.
- Python, Node.js and Java: when a peer that isn't trusted sends `X-Forwarded-For` or
  `X-Real-IP`, AIWAF logs one warning per process naming that peer, so a proxy or CDN
  missing from `AIWAF_TRUSTED_PROXIES` shows up in the logs. `AIWAF_TRUSTED_PROXIES` also
  accepts two names: `default` for the runtime's built-in ranges and `cloudflare` for
  Cloudflare's published ranges. Behind Cloudflare, use `default,cloudflare`. The
  Cloudflare ranges are opt-in, since anyone can send requests through Cloudflare.
- Python and Node.js resolve the client address in `aiwaf-rust` and `aiwaf-wasm`
  (`TrustedProxySet`), with trusted networks parsed once per setting. A request with
  31 forged Cloudflare hops costs about 6 µs in Python instead of 360 µs. The
  Python and JavaScript walks remain only as fallbacks for older native packages,
  and parity tests check that both give the same answers. Node.js now writes IPv6
  addresses in canonical form, as Python does, for example `2001:db8::1` for
  `2001:DB8::1`, and an IPv4-mapped address such as `::ffff:a00:1` as IPv4.
- Java parses the trusted proxy list once into masks and caches it by its contents, instead
  of parsing every range on each lookup. With the Cloudflare list, 16 forged
  `X-Forwarded-For` hops cost about 6 µs instead of 350 µs. A plain address entry now
  matches the same address in any form, such as `2001:DB8::1` and `2001:db8::1`, and
  a prefix length must be digits only (`10.0.0.0/+8` is rejected).
- Java: trusted proxies can now be set with the `AIWAF_TRUSTED_PROXIES` environment
  variable, the `aiwaf.trusted-proxies` Spring property, or `security.trusted_proxies`
  in the JSON config file, each replacing the default. The file key takes a list or a
  comma-separated string, `save()` writes it, and loading fails on an invalid entry.
  The default is unchanged: loopback only.
- Python and Rust log parsers no longer drop or misread some valid lines
  ([#34](https://github.com/aiwaf-project/aiwaf/issues/34)). They accept `-` as the
  response size, as in `304` responses and AIWAF's own Flask and FastAPI logs, accept
  whole-number `response-time=` values, and read the trailing `5ms` in AIWAF's logs as
  0.005 seconds. Response times now come only from `response-time=` or a trailing `ms`
  value: a referer or user agent that looks like a number, such as `"1.5"`, is no longer
  read as one. Ships in `aiwaf-rust` 0.2.8, which the Python package already requires.
- Fix the middleware CSV log path so only a trailing `.log` becomes `.csv`
  (Django and Flask middleware plus the `aiwaf_logging` and `debug_csv`
  commands). A `.log` elsewhere in the path, such as in a folder name, and a
  non-`.log` extension now keep the configured path; anyone who relied on the
  old rewrite will see CSV logs move to the configured folder and may need to
  move existing files.
- Write Flask and FastAPI combined access log timestamps in UTC to match their
  `+0000` offset. On non-UTC servers, entries written before and after this fix
  differ by the server's UTC offset; existing log files are not converted.
- Java: read the first client field in access logs, retaining IPv6, IPv4-mapped
  IPv6, and hostname fields verbatim, matching the Python parser. Later IPv4
  fields no longer replace the client address during ingestion.

- Add `audit` to the Python, Node.js and Java command lines. It parses source without
  running it and reports where request input can reach dangerous operations. It's
  report-only and doesn't affect request handling.
- **Security:** SQL injection checks now use a tokenizer instead of four signature rules.
  It flags a value only when it breaks out of a SQL value and continues as SQL, which
  catches attacks with no quote such as `1 OR 1=1` and `1 AND SLEEP(5)`, and MySQL's
  executed `/*!...*/` comments, which bypassed the signature rules. It no longer blocks
  ordinary text such as `"Item" #3` or `Drop table tennis; update your set list`.
  **Upgrade check:** rule names change from `sql_union_select`, `sql_boolean_tautology`,
  `sql_quote_comment` and `sql_stacked_statement` to `sql_breakout_numeric`,
  `sql_breakout_single_quote` and `sql_breakout_double_quote`. Text such as
  `union select password` with no value to close is no longer blocked.
- **Requires `aiwaf-rust` 0.2.8.** Python's SQL check and route checks now run in Rust, with
  no Python copy: one call per request does the walking, decoding, JSON parsing, size limits
  and tokenizer. `aiwaf-rust` adds `policy_sql_inspect`, `RouteRiskChecker`,
  `policy_route_rule` and `policy_sql_tokenizer`. `policy_sql_signature` and
  `policy_sql_signatures` remain for older releases and return tokenizer results. A JSON body
  is checked by its values instead of its raw text, and a literal `+` is no longer lost to
  form decoding. Shared case files run against every copy in CI.
- **Node.js requires `aiwaf-wasm` 0.2.6 for request checks.** The SQL check and route checks
  run in `aiwaf-wasm`, from the same Rust code as Python, with no JavaScript copy.
  `aiwaf-wasm` adds `sql_inspect`, `RouteRiskChecker`, `route_rule` and `sql_tokenizer`.
  Tests and CI build `aiwaf-wasm` from this repository with
  `scripts/build_wasm_from_source.py`.
- **Security:** SQL detection was measured against the OWASP Core Rule Set and libinjection
  test data, and the gaps found were closed. libinjection detection rose from 69.8% to
  94.9%, and its false-positive list from 9 to 1 flagged value. Payloads now caught include
  `WHERE` straight after the quote, `foo) UNION ALL SELECT`, `-6863 union select`,
  `; DROP TABLE`, `-1 + (SELECT ...)`, MSSQL `WAITFOR` and `EXEC` without a semicolon,
  blind payloads such as `' and 526=527`, names found only in SQL such as `pg_sleep(` and
  `information_schema`, `%u` escapes and typographic quotes, and values in XML bodies.
  Text such as `7" #2 CIRCULAR NEEDLE`, `"IS" STAMP` and `BASE; SET SWAROVSKI` passes.
  `scripts/sql_benchmark.py` runs both test sets in CI with minimum results.
- **Security:** detection of OWASP CRS paranoia level 1 and 2 SQL injection tests rose from
  35% to 71% and from 17% to 42%, and libinjection detection to 98.9%, with no more benign
  values flagged. Newly caught: a value that starts with `AND 2771=1709)`, whole statements
  such as `SELECT * FROM users` and `DROP TABLE users;--`, `NOT LIKE` after the quote,
  `x'|email--`, `a'or'1'='1` without spaces, comments glued to keywords such as
  `SELECT/**/password` and `/*!50000`, PostgreSQL casts such as `::int`, calls such as
  `group_concat(`, `char(113)` and `select(user())`, MSSQL names such as `xp_dirtree`,
  `tempdb` and `declare @x`, Oracle packages such as `utl_http`, and MongoDB operators such
  as `[$ne]`. Code such as `await version()` and `delete Math.pow;` passes. Rust and Java
  have the same rules. Also caught: payloads ending in a null byte, as sqlmap sends,
  `ORDER BY 3631` after a breakout, column aliases such as `) AS t FROM`, `admin';`, `'x'!='y`,
  `in (select * from`, `union select col from`, `@x:=(select`, `ALTER TABLE t ADD`, MySQL's
  `1.e(` number trick, `IF((1=2),...)`, `IIF(`, `ELT(`, `CASE WHEN 1=2 THEN`, SQLite's
  `randomblob(`, PostgreSQL's `lo_import(` and `pg_sleep`, and `foo + (SELECT ... WHERE 1=1)`.
  Sizes such as `18';` and phrases such as `5 as a gift from` pass.
  Code such as `await sleep(10)`, `time.sleep(1)` and `sleep(1000)`, Markdown such as
  `` `'limit'` ``, and prose mentioning `sys.tables` now pass, while Oracle's
  `USER_LOCK.SLEEP(5)` is caught.
- **Security:** the SQL check now also reads the URL path, one segment at a time, as in
  `/post/1 OR 1=1`, and the headers: cookie names and values, the path and query string of
  `Referer`, `X-Original-URL` and `X-Rewrite-URL`, and every other header as one value, such as
  `User-Agent`, `X-Forwarded-For`, `Accept-Language` and apps' own `X-` headers. Headers holding
  credentials, framing or browser-set values (`Authorization`, `Accept`, `Content-*`, `Sec-*`,
  `If-*`, `Host`, CSRF tokens, tracing IDs) aren't checked. This applies in Python, Node.js,
  Java and both native pipelines. `aiwaf-rust` adds `policy_sql_inspect_headers` and
  `policy_sql_inspect_path`, and `aiwaf-wasm` adds `sql_inspect_headers` and
  `sql_inspect_path`. Node.js and Python now pass every header and Rust chooses which to
  check. Shared cases are in `tests/fixtures/sql_header_cases.json` and
  `tests/fixtures/sql_path_cases.json`. Python now also
  inspects XML bodies (`application/xml`, `text/xml`, `+xml`). Java's request walker now
  matches the Rust one: it decodes `%uXXXX` escapes, reads XML bodies by their values, and
  checks the same headers.
- Fuzzing for the SQL tokenizer, request walker and route checks, with cargo-fuzz targets
  in `rust/fuzz` run in CI, and random-input tests in `cargo test`. They found that `` in
  the Rust regexes was slow on long non-ASCII input; it's now ASCII-only, up to eight times
  faster on those inputs.
- `init` audits source and saves route-specific checks into the manifest. Requests to those
  routes are checked for patterns that matter to the operation their input reaches, and
  matches are blocked. `AIWAF_INJECTION_RISK_MODE` is `block` by default, and `log` or
  `off` change that. `init --no-audit` and `audit --manifest` are also available.
- Java can now read source with the JDK Compiler Tree API. `aiwaf-cli init --source`
  builds a route manifest without starting the application, including for plain Servlet
  applications, and reads method bodies for API, form and login signals. Source analysis
  needs a JDK.
- Java access-log ingestion now takes the first field of each line as the client, as Python
  does ([#45](https://github.com/aiwaf-project/aiwaf/pull/45)). Logs that put something before
  the client field, such as a syslog header, now record that prefix as the client; strip it
  before ingesting, or log the client first.
- Recognize PATCH HTTP method in Python and Rust access log parsers.
- Rust and WASM: `validate_headers_with_config` now enforces every required header. It
  previously checked only `User-Agent` and `Accept`, and only `HTTP_`-style names. The
  Django, FastAPI, Flask and Node.js middleware already enforced these headers themselves.
- CI builds `aiwaf-rust` from this repository for Python tests instead of installing it from PyPI.

## Python 1.1.8 / Rust-Python 0.2.7 / Node.js 1.1.5 / WASM 0.2.5 / Java 1.3.5 — released 2026-10-14

- Update package versions and matching native dependency requirements for the next release.
- Remove benchmark/profiling utilities and consolidate release documentation into README/CHANGELOG.
- Remove the deprecated Rust floating-point module import.
- Use blocklist/allowlist in Python, JavaScript, Rust/WASM, Java, CLI help and
  website documentation. Retain prior import, method and command aliases.
- Preserve existing CSV filenames, Django database/model identity, stored legacy
  reason tags and native wire compatibility. Accept older configuration exports
  without discarding blocks or exemptions.

## Python 1.1.7 / aiwaf-rust 0.2.6 — native honeypot cache

- Add opt-in Redis and supplied-cache honeypot timing to Flask and FastAPI's
  native pipelines. FastAPI runs cache-backed native checks in its worker thread
  pool. CSV remains the default in both adapters; other policies are unchanged.

- Default Django native honeypot timing to Django's configured cache, with an
  optional `honeypot_cache_alias`. Explicit CSV and native memory remain available.
- Delegate timestamp I/O to Django while Rust owns timing, TTL validation,
  exemptions, and block decisions. Other native policy stores retain CSV behavior.
- Return generic HTTP 503 for cache failures or invalid state. Reject DummyCache
  and configured ignored cache errors; warn when LocMemCache isolates workers.
- Leave expiry cleanup to cache TTL so a stale POST cannot delete a concurrent
  GET refresh. Until the next GET or cache expiry, repeated expired-page POSTs
  continue to return 409. Existing timestamps are not migrated between backends.

## Node.js 1.1.4 / Java 1.3.4 — blocklist expiry concurrency fixes

- Make Node blocklist request checks read-only. Database cleanup deletes only
  rows still expired when the delete executes; CSV cleanup checks the latest
  rows under the same cross-process lock used by blocklist writes.
- Reload Java CSV and file storage under a shared JVM and OS file lock for each
  operation. Listing filters expiry without rewriting disk; mutations preserve
  updates from other instances and processes and report persistence failures.
- Verify refreshed blocks survive cleanup and concurrent writers retain all
  unrelated blocks. These fixes are separate from offline training replay.

## Python 1.1.6 / aiwaf-rust 0.2.5 — training replay protection

- Make Flask CLI blocklist listing read-only. Expiry filtering no longer writes
  an older snapshot over blocks concurrently added or refreshed by a trainer.
- Display the canonical block date in CLI output instead of reporting Unknown
  when CSV entries use `added_date` rather than the old `timestamp` field.

- Persist Rust-owned enforcement receipts independently of blocklist expiry and
  manual unblocking. Reusing handled requests cannot extend or recreate a block.
- Apply 404 thresholds and anomaly enforcement to fresh evidence in Flask,
  FastAPI, and Django, while retaining full history for model fitting and learning.
- Serialize trainers with a cross-process file lock and atomically persist
  SHA-256 receipts. Preserve receipts across log rotation and application restarts.
- Require the matching native package; missing capabilities and corrupt receipt
  state fail visibly instead of silently allowing replay.

## Node.js dependency security updates

- Node.js 1.1.4 / WASM 0.2.4 share Rust-owned offline enforcement receipts with
  Python. Historical requests cannot extend or recreate handled blocks; fresh
  404 and anomaly evidence must independently satisfy enforcement thresholds.
- Persist Node receipts across restarts and serialize offline trainers. Report
  missing native APIs, invalid state, and storage failures with a CLI failure.
- Keep Java model training free of blocklist side effects, verified by a new
  runtime-state regression test. File storage concurrency is fixed separately.

- Upgrade Jest, Fastify, and the NestJS test dependencies to patched releases.
- Replace the direct deprecated glob 8 dependency with maintained glob 13.
- Remove broad transitive overrides that forced incompatible parser versions;
  apply targeted fixes for qs and the NYC loader's YAML dependency instead.
- Audit development dependencies as well as production dependencies in npm
  release validation.

## Python 1.1.4 

- Detect the single installed framework for bare CLI commands; require an
  explicit choice when detection is ambiguous. Add the `fastapi` CLI alias.
- Reuse existing project and user CSV directories in the Flask management CLI.
- Standardize framework CSV initialization on shared policy files. Import
  legacy runtime CSV data at startup, preserving expiry times and metadata,
  retaining original sources and backups, and preventing migration replay.
- Preserve keyword frequencies and runtime history in auxiliary metadata.
- Use UTF-8 for Python fallback CSV I/O to match Rust reads and writes.
- Retain `aiwaf-rust>=0.2.3`; no new native API is required for these changes.

## Next releases — ELv2 migration

- Python and Node.js 1.1.2, Rust/Python and WASM 0.2.2, and Java 1.3.3 adopt
  standard Elastic License 2.0 for original project code, with retained MIT
  contributions and separately licensed IPinfo Lite data identified in NOTICE.
- Preserve the earlier MIT permissions and notices; do not retroactively
  replace licenses on previously distributed releases.
- Include LICENSE, NOTICE, and licenses/ in release packaging, and align
  package license metadata and WASM generation with the new terms.
- Synchronize the Python runtime version with its package metadata. The
  internal Rust core crate advances to 0.2.1.

See the [README license section](README.md#license) for version boundaries
and the release automation section for validation requirements.

## Java 1.3.0

- Hardened Redis operation with fail-open/fail-closed policies, bounded
  connection and pool waits, latency/pool diagnostics, non-blocking key scans,
  and state-schema compatibility guards for rolling upgrades. Java 1.3
  explicitly supports standalone Redis and rejects Sentinel/Cluster modes.

## Java 1.2.0

- Added scoped per-engine storage contexts and a Redis backend with atomic,
  distributed rate-limit, honeypot, UUID-score, and anomaly-history state.
- Aligned path, IP, geo-only, and route-level logging exemption behavior with
  Python.
- Added Python-style JSON configuration loading, environment overrides, deep
  merge, validation, saving, and broader Spring property coverage.
- Aligned Java defaults for private-IP exemptions and anomaly detection with
  Python.
- Added Spring Boot servlet auto-configuration with live MVC route, annotation,
  and JPA UUID-field discovery.
- Load generated path manifests at runtime while preserving explicit path-rule
  precedence.
- Replaced the external `mmdblookup` process with the native Java MaxMind DB
  reader and bounded country caching.
- Added Python-compatible reputation weights, metadata, and progressive
  15-minute, 1-hour, and 24-hour default blocks; explicit permanent blocking
  remains available.
- Added Spring property and environment configuration for the new runtime
  behavior.

## 1.0.8

- Require `aiwaf-rust>=0.2.1` for the optional Rust extra.
- Normalize HTTP headers before Rust validation so valid FastAPI requests are not blocked.
- Skip the Rust header validator when FastAPI's Rust path is disabled.

## 1.0.7

- Added reputation-based IP blocking with weighted offenses, progressive
  temporary blocks, expiration handling, and richer stored metadata.
- Added automatic legacy blocklist compatibility and backend-aware migration
  commands for Django, Flask, and FastAPI.
- Added legacy CSV schema detection and safe conversion of imported permanent
  blocks.
- Added request payload-field inference to generated path manifests.
- Enabled installed `aiwaf_rust` capabilities automatically, with Python
  fallback when the extension or a specific capability is unavailable.
