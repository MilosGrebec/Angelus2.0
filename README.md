# Angelus 2.0

Angelus 2.0 is software for **creating, training, and testing custom computer vision models**. It's made using **TensorFlow Object Detection**, and the desktop interface uses **CustomTkinter**.

## Recognition and Media

Angelus 2.0 won second place in the applications category at the 2025 Nojman programming competition in Senta. [Competition results from Tehnička škola Kikinda](https://www.tsk.edu.rs/index.php/ucenici/redovni-ucenici/ucenik-generacije/8-vesti/526-uspeh-nasih-ucenika-na-takmicenju-nojman)

Radio Television of Vojvodina (RTV) interviewed Miloš Grebec about the project. [Read the RTV report (in Serbian)](https://www.rtv.rs/sr_lat/vojvodina/banat/ucenici-kikindske-tehnicke-skole-osvojili-nagrade-na-programerskom-takmicenju-u-senti_1605281.html)

## Fun Fact

This project cost me an arm and a leg in terms of my hair. I was so nervous and stressed while doing this that I started balding.

Well, jokes aside, setting up TensorFlow was hard.

Angelus 2.0 is the project that I worked on the most, and it took me the most amount of time, but it was also the most fun to do.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and clone or download this repository. The setup targets 64-bit Windows and x86-64 Linux. On Arch Linux, install the system libraries and build tools with `sudo pacman -S --needed base-devel tk libglvnd xdg-utils`. Wayland desktops such as Hyprland also need XWayland. On Windows, install the [Microsoft Visual C++ Redistributable (x64)](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) and the [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio) with the Desktop development with C++ workload. The original versions of pandas, pycocotools and PyYAML build from source.

Run this command from the project directory, or double-click `RUN.bat` on Windows.

```sh
uv run --locked python run_angelus.py
```

On the first run, uv selects Python 3.10.9, creates a local `.venv` and installs the versions recorded in `uv.lock`. The launcher downloads the original TensorFlow Object Detection and LabelImg source revisions, verifies the downloads and compiles the Protobuf schemas and Qt resources. This takes a few minutes and requires internet access. To check that setup completed without opening the desktop window, run `uv run --locked python run_angelus.py --check`.

### Tcl/Tk on Linux

The launcher locates the Tcl/Tk files bundled with uv's Python 3.10.9. If the old
standalone interpreter crashes with an `[xcb]` error when opening the window,
build the same Python version with your system Tcl/Tk and point uv to it.
On Arch Linux, use the OpenSSL 3 compatibility package when building Python
3.10.9. This lets the system keep its default OpenSSL version.

```sh
sudo pacman -S --needed pyenv base-devel tk openssl-3 zlib xz libffi
PKG_CONFIG_PATH=/usr/lib/openssl-3/pkgconfig pyenv install -s 3.10.9
angelus_python="$(pyenv root)/versions/3.10.9/bin/python3.10"
"$angelus_python" -c 'import ssl, tkinter; print(ssl.OPENSSL_VERSION, tkinter.TkVersion)'
uv run --locked --python "$angelus_python" python run_angelus.py
```

### Run detection with an existing model

The app opens with an empty model list on a clean checkout. Download one or more trained model folders from the [Angelus model archive](https://drive.google.com/drive/folders/1xlXyUtmcuQZGdJvzXqrbQz5j-jKbZuzW), or reuse your own. Place each model folder inside `zavrseni modeli/` in the project directory. Each folder should contain `pipeline.config`, `label_map.pbtxt`, and the TensorFlow checkpoint files. Restart Angelus, select a model and press **Start** with a camera connected.

### Prepare for training

1. Download [SSD MobileNet V2 FPNLite 320×320](https://storage.googleapis.com/download.tensorflow.org/models/object_detection/tf2/20200711/ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8.tar.gz) from the TensorFlow Model Zoo.
2. Extract the model folder into `Tensorflow/workspace/pre-trained-models/`. The model's `pipeline.config` and `checkpoint/` should be directly inside the extracted model folder.
3. Annotate images in Pascal VOC format with **Label**, then use **Separate** to open the train and test directories. Put each image and its XML annotation together in the appropriate directory before pressing **Train**.

CPU training and inference are available with TensorFlow 2.9.0. For NVIDIA acceleration on native Windows, the original TensorFlow build expects CUDA 11.2 and cuDNN 8. Training speed depends on the hardware and dataset size.

---

## Application Overview

Here is how Angelus looks when you first open it.

<img width="899" height="722" alt="Angelus 2.0 main interface" src="https://github.com/user-attachments/assets/8eaa8cc8-2fbf-45ee-be89-04caa0155994" />

There are some custom models that I or you have already trained, and you can choose them from the combo box on the left.

That big white space is going to be your camera. When you press **Start**, it will turn on, and your chosen model will be loaded.

## Creating Your Own Model

Now, on to the **Make Your Own Model** button.

When you press it, this window will open.

<img width="697" height="925" alt="Angelus 2.0 custom model creation" src="https://github.com/user-attachments/assets/9445072b-9cf0-4349-a137-c05291b7e604" />

Here, you can make your own model and see just how magical data collection is.

First, you input your model name. Then, when you press the **FOLDER** button, it will give you a folder where you can put images of your object(s).

Then you have to label them. That is done with **LabelImg**. There is an example there.

<img width="695" height="926" alt="Angelus 2.0 dataset preparation and image labeling" src="https://github.com/user-attachments/assets/5f5c8a93-f43e-41ae-acae-3409697b28d1" />

## Training Your Model

All that is left is to separate the images into training and test parts, pick the best ones for testing and all the others for training, and then press **Train**.

While Angelus is training, it will not be responding, and your GPU and CPU usage are going to spike to 100% (depending on what you have).

Personally, I used this to test how well I built my PC (I custom-built it). I used it to test the temperatures of my GPU and CPU while Angelus was training the models.

When Angelus starts responding again, you can just restart it, and you will have your custom model in the combo box.
