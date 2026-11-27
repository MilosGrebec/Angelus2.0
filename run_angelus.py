"""Launch Angelus with the pinned TensorFlow Object Detection source tree."""

import argparse
import hashlib
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import zipfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MODELS_REVISION = "29c16742537286ba9e4e8aa9163dc65958f77730"
MODELS_URL = f"https://codeload.github.com/tensorflow/models/tar.gz/{MODELS_REVISION}"
MODELS_SHA256 = "2bf508da3b239f8a3e2902a0782a654867f0e8cf221279bb55630b8c318d5b79"
TFRECORD_REVISION = "07d3e8d86415fa96ac86ac3c72cf999eac96b74b"
TFRECORD_URL = (
    "https://raw.githubusercontent.com/nicknochnack/GenerateTFRecord/"
    f"{TFRECORD_REVISION}/generate_tfrecord.py"
)
TFRECORD_SHA256 = "ec38098aa5c44c2a7700622a123643adaad463c19f9301ff7a3f69588a674709"
PROTOC_VERSION = "3.15.6"
PROTOC_ASSETS = {
    "linux": ("linux-x86_64", "38a2f024a0ce68897b1868c59b613939bd41f16c0c8d8890843eccdbbf46ab00"),
    "win32": ("win64", "d4cd42275a32c3dbc194aa3c884a5b487688befcf5e03e5aa7837702a779ba30"),
}
LABELIMG_REVISION = "b33f965b6d14c14f1e46b247f1bf346e03f2e950"
LABELIMG_URL = f"https://codeload.github.com/HumanSignal/labelImg/tar.gz/{LABELIMG_REVISION}"
LABELIMG_SHA256 = "faf68724ac2aae7359596c99a4fc0dae876f75ee8c29bae270b917f10ae2527f"
RUNTIME = ROOT / ".angelus" / f"{MODELS_REVISION[:12]}-{TFRECORD_REVISION[:12]}-{LABELIMG_REVISION[:12]}-{PROTOC_VERSION}"
LABELIMG_DIR = RUNTIME / "labelImg"


def configure_tk():
    if sys.platform != "linux":
        return

    import tkinter

    # Older uv-managed Python builds look for Tcl/Tk at the build machine's path.
    runtime_lib = Path(sys.base_prefix) / "lib"
    tcl = runtime_lib / f"tcl{tkinter.TclVersion}"
    tk = runtime_lib / f"tk{tkinter.TkVersion}"
    if (tcl / "init.tcl").is_file() and (tk / "tk.tcl").is_file():
        os.environ.setdefault("TCL_LIBRARY", str(tcl))
        os.environ.setdefault("TK_LIBRARY", str(tk))


def download(url, destination, expected_sha256):
    with urlopen(url, timeout=60) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)

    digest = hashlib.sha256()
    with destination.open("rb") as downloaded:
        for chunk in iter(lambda: downloaded.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError(f"Download checksum mismatch for {url}")


def extract_source(archive, archive_root, destination, prefixes=()):
    with tarfile.open(archive) as contents:
        for member in contents:
            if not member.isfile() or not member.name.startswith(f"{archive_root}/"):
                continue
            relative = member.name[len(archive_root) + 1:]
            if prefixes and not relative.startswith(prefixes):
                continue
            target = (destination / relative).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unexpected archive path: {member.name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with contents.extractfile(member) as entry, target.open("wb") as output:
                shutil.copyfileobj(entry, output)


def prepare_runtime():
    if not RUNTIME.is_dir():
        print("Setting up TensorFlow Object Detection API and LabelImg...", flush=True)
        RUNTIME.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=RUNTIME.parent) as temporary_directory:
            temporary = Path(temporary_directory)
            archive = temporary / "models.tar.gz"
            download(MODELS_URL, archive, MODELS_SHA256)

            source_name = f"models-{MODELS_REVISION}"
            source = temporary / source_name
            extract_source(
                archive, source_name, source,
                ("research/object_detection/", "research/slim/", "official/", "orbit/"),
            )

            platform_asset, protoc_checksum = PROTOC_ASSETS[sys.platform]
            protoc_url = (
                "https://github.com/protocolbuffers/protobuf/releases/download/"
                f"v{PROTOC_VERSION}/protoc-{PROTOC_VERSION}-{platform_asset}.zip"
            )
            protoc_archive = temporary / "protoc.zip"
            download(protoc_url, protoc_archive, protoc_checksum)
            executable_name = "protoc.exe" if sys.platform == "win32" else "protoc"
            protoc = temporary / executable_name
            with zipfile.ZipFile(protoc_archive) as compiler, compiler.open(f"bin/{executable_name}") as entry:
                with protoc.open("wb") as output:
                    shutil.copyfileobj(entry, output)
            protoc.chmod(0o755)

            research = source / "research"
            protos = sorted((research / "object_detection" / "protos").glob("*.proto"))
            subprocess.run(
                [str(protoc), "-I.", "--python_out=.", *(proto.relative_to(research).as_posix() for proto in protos)],
                cwd=research,
                check=True,
            )
            download(TFRECORD_URL, source / "generate_tfrecord.py", TFRECORD_SHA256)

            labelimg_archive = temporary / "labelImg.tar.gz"
            download(LABELIMG_URL, labelimg_archive, LABELIMG_SHA256)
            labelimg = source / "labelImg"
            extract_source(labelimg_archive, f"labelImg-{LABELIMG_REVISION}", labelimg)
            subprocess.run(
                [sys.executable, "-m", "PyQt5.pyrcc_main", "-o", "libs/resources.py", "resources.qrc"],
                cwd=labelimg,
                check=True,
            )
            try:
                source.rename(RUNTIME)
            except OSError:
                if not RUNTIME.is_dir():
                    raise

    return RUNTIME


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify imports without opening the GUI.")
    args = parser.parse_args()

    configure_tk()
    os.chdir(ROOT)
    runtime = prepare_runtime()
    paths = [str(runtime / "research"), str(runtime / "research" / "slim"), str(runtime)]
    sys.path[:0] = paths
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)

    if args.check:
        import tkinter

        tkinter.Tcl()
        runpy.run_path(str(ROOT / "Angleus2.0.py"))
        subprocess.run(
            [sys.executable, "-c", "import labelImg"],
            cwd=LABELIMG_DIR,
            check=True,
        )

        from object_detection import model_main_tf2  # noqa: F401

        print("Angelus dependencies and training imports are ready.")
    else:
        runpy.run_path(str(ROOT / "Angleus2.0.py"), run_name="__main__")


if __name__ == "__main__":
    main()
