#!/usr/bin/env python3
"""Build, pre-upload-verify, and upload the Sonatype Central bundle for aiwaf-java without repackaging."""

from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

CHECKSUM_ALGORITHMS = ("md5", "sha1", "sha256", "sha512")


def read_pom_coords(pom_path: Path) -> tuple[str, str, str]:
    root = ET.parse(pom_path).getroot()
    ns = {"m": root.tag.split("}")[0].lstrip("{")} if "}" in root.tag else {}
    group_id = root.findtext("m:groupId", namespaces=ns)
    artifact_id = root.findtext("m:artifactId", namespaces=ns)
    version = root.findtext("m:version", namespaces=ns)
    assert group_id and artifact_id and version, f"Missing groupId/artifactId/version in {pom_path}"
    return group_id, artifact_id, version


def bundle_prefix(group_id: str, artifact_id: str, version: str) -> str:
    return f"{group_id.replace('.', '/')}/{artifact_id}/{version}"


def expected_artifact_names(artifact_id: str, version: str) -> tuple[str, str, str, str]:
    base = f"{artifact_id}-{version}"
    return (f"{base}.pom", f"{base}.jar", f"{base}-sources.jar", f"{base}-javadoc.jar")


def compute_digest(data: bytes, alg: str) -> str:
    return hashlib.new(alg, data).hexdigest()


def sign_file(file_path: Path, asc_path: Path, passphrase: str | None) -> None:
    cmd = ["gpg", "--batch", "--yes", "--armor", "--detach-sign", "--output", str(asc_path)]
    stdin_data = None
    if passphrase:
        cmd.extend(["--pinentry-mode", "loopback", "--passphrase-fd", "0"])
        stdin_data = passphrase
    cmd.append(str(file_path))
    proc = subprocess.run(cmd, input=stdin_data, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"gpg sign failed for {file_path.name}: {proc.stderr or proc.stdout}")


def build_bundle(pom_path: Path, target_dir: Path, output_zip: Path, passphrase: str | None) -> Path:
    group_id, artifact_id, version = read_pom_coords(pom_path)
    prefix = bundle_prefix(group_id, artifact_id, version)
    pom_name, jar_name, sources_name, javadoc_name = expected_artifact_names(artifact_id, version)

    source_files = {
        pom_name: pom_path.resolve(),
        jar_name: (target_dir / jar_name).resolve(),
        sources_name: (target_dir / sources_name).resolve(),
        javadoc_name: (target_dir / javadoc_name).resolve(),
    }
    for name, src in source_files.items():
        if not src.is_file():
            raise FileNotFoundError(f"Missing expected release artifact {src} (for {name})")

    output_zip = output_zip.resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    if output_zip.exists():
        output_zip.unlink()

    with tempfile.TemporaryDirectory(prefix="aiwaf-central-stage-") as raw_stage:
        stage_dir = Path(raw_stage) / prefix
        stage_dir.mkdir(parents=True, exist_ok=True)
        for name, src in source_files.items():
            dest = stage_dir / name
            shutil.copy2(src, dest)
            raw = dest.read_bytes()
            sign_file(dest, stage_dir / f"{name}.asc", passphrase)
            for alg in CHECKSUM_ALGORITHMS:
                (stage_dir / f"{name}.{alg}").write_text(compute_digest(raw, alg), encoding="utf-8")

        with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(stage_dir.iterdir()):
                if item.is_file():
                    zf.write(item, f"{prefix}/{item.name}")
    print(f"Built Central bundle {output_zip}")
    return output_zip


def parse_sha256_manifest(sha256_file: Path, pom_name: str) -> dict[str, str]:
    recorded: dict[str, str] = {}
    for line in sha256_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, path_part = line.split(None, 1)
        filename = Path(path_part.strip()).name
        if filename == "pom.xml":
            filename = pom_name
        recorded[filename] = digest.lower()
    return recorded


def verify_bundle(pom_path: Path, bundle_zip: Path, sha256_file: Path, *, verify_gpg: bool = True) -> None:
    if not bundle_zip.is_file():
        raise FileNotFoundError(f"Missing Central bundle {bundle_zip}")
    group_id, artifact_id, version = read_pom_coords(pom_path)
    prefix = bundle_prefix(group_id, artifact_id, version)
    pom_name, jar_name, sources_name, javadoc_name = expected_artifact_names(artifact_id, version)
    required_artifacts = (pom_name, jar_name, sources_name, javadoc_name)

    recorded = parse_sha256_manifest(sha256_file, pom_name)
    for name in (jar_name, sources_name, javadoc_name):
        if name not in recorded:
            raise AssertionError(f"Recorded sha256 manifest {sha256_file} missing {name}")

    with tempfile.TemporaryDirectory(prefix="aiwaf-central-verify-") as raw_tmp, zipfile.ZipFile(bundle_zip, "r") as zf:
        extract_dir = Path(raw_tmp)
        names = set(zf.namelist())
        for name in required_artifacts:
            entry = f"{prefix}/{name}"
            if entry not in names:
                raise AssertionError(f"Bundle missing {entry}")
            data = zf.read(entry)
            actual_sha256 = compute_digest(data, "sha256")
            if name in recorded and actual_sha256 != recorded[name]:
                raise AssertionError(
                    f"Bundle entry {entry} sha256 {actual_sha256} does not match recorded {recorded[name]}"
                )
            for alg in CHECKSUM_ALGORITHMS:
                sum_entry = f"{entry}.{alg}"
                if sum_entry not in names:
                    raise AssertionError(f"Bundle missing checksum {sum_entry}")
                expected_sum = compute_digest(data, alg)
                actual_sum = zf.read(sum_entry).decode("utf-8").strip()
                if actual_sum != expected_sum:
                    raise AssertionError(f"Checksum mismatch for {sum_entry}: {actual_sum} != {expected_sum}")
            asc_entry = f"{entry}.asc"
            if asc_entry not in names:
                raise AssertionError(f"Bundle missing signature {asc_entry}")
            if verify_gpg:
                data_file = extract_dir / name
                asc_file = extract_dir / f"{name}.asc"
                data_file.write_bytes(data)
                asc_file.write_bytes(zf.read(asc_entry))
                proc = subprocess.run(
                    ["gpg", "--batch", "--verify", str(asc_file), str(data_file)],
                    text=True,
                    capture_output=True,
                )
                if proc.returncode != 0:
                    raise AssertionError(f"GPG signature verification failed for {asc_entry}: {proc.stderr or proc.stdout}")
    print(f"Verified Central bundle {bundle_zip} against recorded artifact hashes")


def encode_multipart_bundle(field_name: str, bundle_path: Path) -> tuple[bytes, str]:
    boundary = f"----aiwaf-central-{uuid.uuid4().hex}"
    filename = bundle_path.name
    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8")
    footer = f"\r\n--{boundary}--\r\n".encode("utf-8")
    body = header + bundle_path.read_bytes() + footer
    return body, f"multipart/form-data; boundary={boundary}"


def upload_bundle(
    pom_path: Path,
    bundle_zip: Path,
    username: str,
    password: str,
    *,
    base_url: str = "https://central.sonatype.com",
    publishing_type: str = "AUTOMATIC",
    wait_max_seconds: int = 1800,
    poll_interval_seconds: int = 5,
) -> str:
    if not bundle_zip.is_file():
        raise FileNotFoundError(f"Missing Central bundle {bundle_zip}")
    group_id, artifact_id, version = read_pom_coords(pom_path)
    deployment_name = f"{group_id}:{artifact_id}:{version}"
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    auth_header = f"UserToken {token}"

    upload_query = urllib.parse.urlencode({"name": deployment_name, "publishingType": publishing_type})
    upload_url = f"{base_url.rstrip('/')}/api/v1/publisher/upload?{upload_query}"
    body, content_type = encode_multipart_bundle("bundle", bundle_zip)
    req = urllib.request.Request(
        upload_url,
        data=body,
        method="POST",
        headers={"Authorization": auth_header, "Content-Type": content_type},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            deployment_id = resp.read().decode("utf-8").strip().strip('"')
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Central upload failed (HTTP {exc.code}): {detail}") from exc
    if not deployment_id:
        raise RuntimeError("Central upload returned empty deployment ID")
    print(f"Uploaded bundle {bundle_zip} (deploymentId={deployment_id}, publishingType={publishing_type})")

    status_url = f"{base_url.rstrip('/')}/api/v1/publisher/status?{urllib.parse.urlencode({'id': deployment_id})}"
    deadline = time.monotonic() + wait_max_seconds
    last_state = None
    while time.monotonic() < deadline:
        time.sleep(poll_interval_seconds)
        status_req = urllib.request.Request(
            status_url,
            data=b"",
            method="POST",
            headers={"Authorization": auth_header},
        )
        try:
            with urllib.request.urlopen(status_req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.HTTPError, http.client.HTTPException) as exc:
            detail = exc.read().decode("utf-8", errors="replace") if isinstance(exc, urllib.error.HTTPError) else str(exc)
            raise RuntimeError(f"Central status check failed: {detail}") from exc
        state = str(payload.get("deploymentState") or "")
        last_state = state
        print(f"Deployment {deployment_id} state: {state}")
        if state == "PUBLISHED":
            return deployment_id
        if state == "FAILED":
            raise RuntimeError(f"Deployment {deployment_id} failed: {json.dumps(payload.get('errors') or payload)}")
    raise TimeoutError(f"Deployment {deployment_id} timed out (last state: {last_state})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build, verify, and upload a Sonatype Central bundle.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--pom", type=Path, required=True)
    p_build.add_argument("--target-dir", type=Path, required=True)
    p_build.add_argument("--output", type=Path, required=True)

    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--pom", type=Path, required=True)
    p_verify.add_argument("--bundle", type=Path, required=True)
    p_verify.add_argument("--sha256-file", type=Path, required=True)
    p_verify.add_argument("--skip-gpg-verify", action="store_true")

    p_upload = sub.add_parser("upload")
    p_upload.add_argument("--pom", type=Path, required=True)
    p_upload.add_argument("--bundle", type=Path, required=True)
    p_upload.add_argument("--base-url", default="https://central.sonatype.com")
    p_upload.add_argument("--publishing-type", default="AUTOMATIC")
    p_upload.add_argument("--wait-max-seconds", type=int, default=1800)
    p_upload.add_argument("--poll-interval-seconds", type=int, default=5)

    args = parser.parse_args()
    if args.command == "build":
        build_bundle(args.pom, args.target_dir, args.output, os.environ.get("GPG_PASSPHRASE"))
    elif args.command == "verify":
        verify_bundle(args.pom, args.bundle, args.sha256_file, verify_gpg=not args.skip_gpg_verify)
    elif args.command == "upload":
        username = os.environ.get("CENTRAL_TOKEN_USERNAME")
        password = os.environ.get("CENTRAL_TOKEN_PASSWORD")
        if not username or not password:
            print("Missing CENTRAL_TOKEN_USERNAME or CENTRAL_TOKEN_PASSWORD", file=sys.stderr)
            return 1
        upload_bundle(
            args.pom,
            args.bundle,
            username,
            password,
            base_url=args.base_url,
            publishing_type=args.publishing_type,
            wait_max_seconds=args.wait_max_seconds,
            poll_interval_seconds=args.poll_interval_seconds,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
