# SETUP: deploy the explainer as cos.volatility.fit on the Raspberry Pi

The explainer (`explainer/`, FastAPI + a static page) runs behind the `volatility-auth` Authelia/nginx
stack, exactly like fit-service. It is stateless: no database, no volume, no secrets.

The Pi has a 64-bit kernel but a 32-bit userspace and an old Docker, so **never build on the Pi**.
Cross-build an **arm64** image on the Windows desktop (WSL2) and ship the tar; the Pi runs it with
`security_opt: [seccomp=unconfined]`.

## 0. Prerequisites

- The auth stack is up on the Pi (`~/homelab-auth/auth`): it owns the external `proxy` network and
  the docker nginx on `127.0.0.1:8080`.
- DNS: `cos.volatility.fit` resolves to the Pi (a `*.volatility.fit` wildcard A record covers it).
- WSL build env: Docker Engine + buildx + arm64 emulation in WSL2 Ubuntu, set up once as in
  fit-service's `deploy/SETUP.md` step 0. The binfmt registration is lost on every WSL shutdown:
  ```sh
  sudo docker run --privileged --rm tonistiigi/binfmt --install arm64
  ```

## 1. Build (desktop, Windows cmd, repo root, after committing)

```
deploy\build-arm64.bat
```
Builds from `git archive HEAD`, refuses a dirty tree, stamps the commit as the image's
`org.opencontainers.image.revision` label, writes `pyamcos-arm64.tar`. The build imports
`pyamcos.cos_core` and `explainer.app`, so a broken extension fails here.

## 2. Ship (tar + compose.yml together, every time; never hand-edit compose.yml on the Pi)

```
scp pyamcos-arm64.tar compose.yml frenchcommando@raspberrypi:~/pyamcos/
```
First time only: `git clone https://github.com/FrenchCommando/pyamcos.git ~/pyamcos` on the Pi.

## 3. Load and run (Pi)

```sh
cd ~/pyamcos
previous=$(docker images -q pyamcos:arm64)
docker load -i pyamcos-arm64.tar
docker compose up -d --force-recreate app
docker inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' pyamcos:arm64
# remove exactly the image this deploy replaced, nothing else
if [ -n "$previous" ] && [ "$previous" != "$(docker images -q pyamcos:arm64)" ]; then docker rmi "$previous"; fi
```
The `platform (linux/arm64) does not match host (linux/arm/v7)` warning is expected and harmless.

**Never clean up with `docker image prune`, not even with filters.** The Pi hosts other apps:
`prune` removes every dangling image that matches, and fit-service's images carry the same
`org.opencontainers.image.revision` label, so a label filter does not scope it to pyamcos. Remove
the replaced image by its ID, as above.

## 4. Wire into the auth stack (Pi, first time only)

```sh
cp ~/pyamcos/deploy/nginx/cos.conf ~/homelab-auth/auth/nginx/conf.d/cos.conf
docker compose -f ~/homelab-auth/auth/compose.yml exec nginx nginx -t
docker compose -f ~/homelab-auth/auth/compose.yml exec nginx nginx -s reload
```
Add under `access_control.rules` in `~/homelab-auth/auth/authelia/configuration.yml`:
```yaml
    - domain: cos.volatility.fit
      policy: two_factor
```
then `docker compose -f ~/homelab-auth/auth/compose.yml restart authelia`. Sessions are in memory,
so this logs everyone out of every volatility.fit app once.

## 5. Edge nginx + TLS (Pi, first time only)

Add a `cos.volatility.fit` server block to `/etc/nginx/sites-enabled/volatility-auth`, a copy of the
`fit.volatility.fit` block (proxy to `127.0.0.1:8080`, `X-Forwarded-Proto https`, 600 s timeouts),
listening on 80. Then:
```sh
sudo nginx -t && sudo systemctl reload nginx
sudo certbot --nginx -d cos.volatility.fit
```

## 6. Verify

```sh
curl -sI -H "Host: cos.volatility.fit" -H "X-Forwarded-Proto: https" http://127.0.0.1:8080/
```
Expect a `302` to `auth.volatility.fit`. In a browser: `https://cos.volatility.fit` → Authelia → the page.

## Updating later

Steps 1–3 only.
