# Hosting your own browser extractor

The pipr browser extractor is a static web application. It has no server side archive processing, no upload endpoint, no database, and no required backend. A web server only serves fixed JavaScript, WebAssembly, HTML, and CSS files.

Self hosting lets you control which code recipients receive, where service metadata is logged, when updates roll out, and whether the application is available inside a private network. It does not remove the need to trust the host. Whoever controls the served JavaScript can alter extraction behavior, so use a host and deployment path you control.

## What the app does locally

The application performs archive parsing, scrypt key derivation, AES-GCM decryption, decompression, archive creation, and archive encryption in the browser. Archive bytes and passwords are not intentionally transmitted anywhere.

The page currently uses this content security policy:

```text
default-src 'self';
script-src 'self' 'wasm-unsafe-eval';
style-src 'self';
img-src 'self' data:;
connect-src 'self';
worker-src 'self';
object-src 'none';
base-uri 'none';
form-action 'self';
frame-ancestors 'none'
```

`connect-src 'self'` prevents deliberate third party network calls, but a hostile host controls the same origin. Treat this as a hardening layer, not proof against a compromised server. Browsers ignore `frame-ancestors` when it is delivered in a meta element, so a self hosted deployment should also send the content security policy as an HTTP response header when the host supports headers. GitHub Pages cannot set custom response headers; its pages therefore rely on the other meta directives plus normal browser framing protections rather than a host enforced `frame-ancestors` policy.

## Requirements

Serve the app from HTTPS for real deployments. WebCrypto and service worker behavior depend on a secure browser context, and the application also uses a dedicated worker. `http://localhost` is treated as a secure local development context by modern browsers, but LAN HTTP deployment is not equivalent.

You need:

* A static HTTPS web server or static file host.
* Correct MIME type `application/wasm` for `.wasm` files.
* Enough memory and CPU on each client device. scrypt uses about 128 MiB per derivation, browser creation caps input at 1 GiB and 4096 files, streamed fast archives are decoded in bounded blocks, other browser decoding is limited to 256 MiB, and the WebAssembly memory ceiling is 1 GiB.
* No server side runtime, package installation, or user account system.

Do not serve the app through a path that rewrites or injects third party scripts, advertising, analytics, or optimization code.

## Build from source

The canonical build recipe is the same one used by the repository's Pages workflow.

```sh
git clone https://github.com/Alx8g/pipr.git
cd pipr

git clone --depth 1 --branch 7.0.1 https://github.com/emscripten-core/emsdk.git "$HOME/emsdk"
"$HOME/emsdk/emsdk" install 7.0.1
"$HOME/emsdk/emsdk" activate 7.0.1
. "$HOME/emsdk/emsdk_env.sh"

bash web/build-wasm.sh
```

For verification, install the native build dependencies described in the README. The web tests also need Node and the `unzip` command. Then run:

```sh
make NO_ZIP=1 pipr
node web/test_wasm.mjs
node web/test_web.mjs
```

The full native suites are `make test` and `make test-aesgcm`. They verify the native implementation rather than the hosted page itself, but they are useful when auditing a build.

## Files to deploy

After building, deploy these eleven files together as one immutable set:

```text
index.html
app.js
style.css
sw.js
worker.js
zip_writer.js
format.js
pipr_creator.js
pipr_crypto.js
pipr_decoder.js
pipr_decoder.wasm
```

For example:

```sh
mkdir -p dist/pipr
cp web/index.html web/app.js web/style.css web/sw.js web/worker.js \
  web/zip_writer.js web/format.js web/pipr_creator.js web/pipr_crypto.js \
  web/pipr_decoder.js web/pipr_decoder.wasm dist/pipr/
```

Do not mix files from different commits or builds. `pipr_decoder.js` and `pipr_decoder.wasm` are generated together.

The application uses relative paths, so it can live under a subpath such as `https://example.com/tools/pipr/`. The service worker registration is `./sw.js`, so its scope is that directory.

## Recipient link caveat

The generated recipient note in `web/pipr_creator.js` currently contains the upstream extractor URL:

```text
https://alx8g.github.io/pipr/
```

If your deployment is meant to keep recipients on your own copy, replace that URL with your own HTTPS URL before deployment. This is a text replacement in the source or in the copied deployment file. Keep the trailing slash if your server depends on it.

Example for the copied deployment file:

```sh
sed -i 's#https://alx8g.github.io/pipr/#https://files.example.com/pipr/#g' \
  dist/pipr/pipr_creator.js
```

Use your real URL rather than the example. This changes only the generated note; extraction does not depend on that hardcoded URL.

## Example nginx configuration

```nginx
server {
    listen 443 ssl;
    server_name files.example.com;

    root /var/www/pipr;
    index index.html;

    add_header Content-Security-Policy "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self'; img-src 'self' data:; connect-src 'self'; worker-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'" always;

    location / {
        try_files $uri $uri/ =404;
    }

    location ~ \.wasm$ {
        types { application/wasm wasm; }
        add_header Cache-Control "no-cache" always;
    }

    location = /sw.js {
        add_header Cache-Control "no-cache" always;
    }
}
```

This example assumes certificate configuration already exists elsewhere in the nginx configuration. The exact TLS setup is host specific.

Other static servers are acceptable if they preserve exact bytes, serve `.wasm` as `application/wasm`, use HTTPS, and do not inject scripts or transform JavaScript.

## Service worker behavior and updates

`sw.js` caches only the eleven explicit application files for offline use. It uses network first behavior when online, does not treat query strings as matching executable files, and falls back to exact cached assets when the network fails. The cache name is currently `pipr-extractor-v8`.

When deploying an update:

1. Build and test the new file set.
2. Deploy all eleven files as one versioned set. A versioned directory plus an atomic symlink switch, or an equivalent static host deployment, avoids mixed versions.
3. Keep `sw.js` uncached or very fresh at the HTTP cache layer so browsers notice updates.
4. Hard refresh once in a browser and confirm the new version works.
5. Keep the old immutable copy if you need rollback or audit comparison.

If you intentionally change the asset list or need to force abandonment of an old offline cache, change `cacheName` in `sw.js` as part of the update. Because fetch behavior is already network first, a cache name bump is not normally required for small compatible updates.

## Validation after deployment

At minimum, perform this smoke test in a browser profile without browser extensions:

1. Open the HTTPS URL directly, not through a redirect chain you do not control.
2. Create a small encrypted archive with a test file.
3. Download or copy the generated archive.
4. Reload the page and extract it.
5. Confirm the file bytes match and the application completes without network errors in browser developer tools.
6. Repeat once with network access disabled after the service worker has installed, if offline behavior matters to you.

For stronger verification, compare the deployed file hashes with hashes from your reviewed build:

```sh
cd dist/pipr
sha256sum index.html app.js style.css sw.js worker.js zip_writer.js \
  format.js pipr_creator.js pipr_crypto.js pipr_decoder.js pipr_decoder.wasm
```

Record those hashes with the source commit. They do not protect users by themselves, but they make accidental deployment drift visible.

## Privacy and operations notes

A static host still sees ordinary service metadata such as request time, IP address, TLS connection metadata, user agent, and which assets were requested. Archive contents and passwords should not appear in URLs, logs, analytics, or error reporting. Do not add logging or analytics scripts without reassessing the privacy model.

If recipients enter the wrong password, decryption failure occurs locally. The host has no password reset or recovery ability.

Self hosting does not make extraction sandboxed. The same malformed archive and resource use caveats in the [threat model](threat-model.md) apply. Recipients should still treat archives as untrusted input and extract into a fresh directory.
