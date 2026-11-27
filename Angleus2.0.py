import customtkinter as ck
import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import messagebox
import numpy as np
import os
import tensorflow as tf
from object_detection.utils import label_map_util
from object_detection.utils import visualization_utils as viz_utils
from object_detection.builders import model_builder
from object_detection.utils import config_util
from object_detection.protos import pipeline_pb2, string_int_label_map_pb2
from google.protobuf import text_format
from pathlib import Path
import shutil
import subprocess
import sys

from run_angelus import LABELIMG_DIR, RUNTIME

WORKSPACE = Path("Tensorflow") / "workspace"
MODELS = Path("zavrseni modeli")
PRETRAINED_MODEL = "ssd_mobilenet_v2_fpnlite_320x320_coco17_tpu-8"


def open_folder(path):
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["xdg-open", str(path)])


class HowApp(ck.CTk):
    def __init__(self):
        super().__init__()
        self.title("Make your own model")
        self.geometry("700x900")
        self.grid_columnconfigure(0,weight=1)
        self.rowconfigure(0,weight=1)

        self.FRAME=ck.CTkScrollableFrame(self,width=700, height=900,corner_radius=0, fg_color="transparent")
        self.FRAME.grid(row=0,column=0,sticky="nsew")
        self.FRAME.grid_columnconfigure(0,weight=1)
        self.label = ck.CTkLabel(self.FRAME, text="How to make and train your own model", font=("Roboto",20))
        self.label.grid(row=0,column=0,pady=20)

        self.label2 = ck.CTkLabel(self.FRAME, text="1.Data Collection", font=("Roboto", 15))
        self.label2.grid(row=1, column=0, pady=10)

        self.text = ck.CTkTextbox(self.FRAME, state="normal", width=600, height=80)
        self.text.grid(row=2,column=0,pady=20,padx=20)
        self.text.insert("0.0","The first step for making your own object detection model is to give it name, input your model name bel-ow, and how many object is it going to detect. For example if you want to make model of you and your  mom, name would be: 'mom,me' with number of objects detecting being 2 with first object name being 'mom' and second 'me'. ")
        self.text.configure(state="disabled")

        self.label2.grid(row=1, column=0, sticky="w", padx=(20, 0))
        self.text.grid(row=2, column=0, pady=20, padx=20)

        self.MFrame=ck.CTkFrame(self.FRAME, fg_color="transparent")
        self.MFrame.grid(row=3,column=0,pady=10)
        self.label3=ck.CTkLabel(self.MFrame,text="Input your model name: ")
        self.label3.grid(row=0,column=0,padx=(20,20))
        self.textbox2=ck.CTkTextbox(self.MFrame,width=100,height=20)
        self.textbox2.grid(row=0,column=1,padx=(0,20))

        self.text2=ck.CTkTextbox(self.FRAME,state="normal",width=600,height=80)
        self.text2.insert("0.0","Second step is to get the actual data and that is pictures, take as many pictures as you can and name    them after your object model name. For example in model: 'mom,me' pictures of your mom would be     mom, mom(1), mom(2) and so on, and me, me(1),me(2)... After you take those pictures with your phone or anything, press the button below and add those pictures to that folder.")
        self.text2.grid(row=4,column=0,pady=10)
        self.text2.configure(state="disabled")

        self.button=ck.CTkButton(self.FRAME,text="Folder", command=self.modelFolder)
        self.button.grid(row=5,column=0,pady=10)

        self.text3=ck.CTkTextbox(self.FRAME,state="normal",width=600,height=100)
        self.text3.insert("0.0","Use LabelImg to annotate your images in Pascal VOC format. Press Label to open it. When you open itpress Open Dir to open your folder with pictures and press W to draw anotation (name of the annotation should be same as object) on exact corner of object, see example below and do that for every object     you want to detect and for every picture. CAUTION: When you finish labeling one image press ctrl+s to  save it.")
        self.text3.grid(row=6,column=0,pady=10)
        self.text3.configure(state="disabled")

        self.button2=ck.CTkButton(self.FRAME,text="Label",command=self.LabelImg)
        self.button2.grid(row=7,column=0,pady=10)

        self.ImgFrame=ck.CTkFrame(self.FRAME,fg_color="transparent")
        self.ImgFrame.grid(row=8,column=0,pady=10)
        self.ImgFrame.grid_rowconfigure(0,weight=1)

        self.Cav1=ck.CTkCanvas(self.ImgFrame,width=200,height=100)
        self.Cav1.grid(row=0,column=0,padx=20)

        self.Cav2=ck.CTkCanvas(self.ImgFrame,width=200,height=100)
        self.Cav2.grid(row=0, column=1, padx=20)
        self.loadimg()

        self.label4= ck.CTkLabel(self.FRAME,text="2.Training", font=("Roboto",15))
        self.label4.grid(row=9,column=0,pady=10,sticky="w",padx=20)

        self.text4=ck.CTkTextbox(self.FRAME,state="normal",width=600,height=80)
        self.text4.grid(row=10,column=0,pady=10)
        self.text4.insert("0.0","Next thing to do is to separate your images to train and test partitions to do that press button below it    will open file explorer in which you will see 2 folders test and train now chose the best and move it to the test folder along with its xml pair, and all others to the train folder. Notice: if your model have 2 objects like 'mom,me' you will chose best looking one for both and move them to one test and train folder.")
        self.text4.configure(state="disabled")

        self.button3=ck.CTkButton(self.FRAME,text="Separate",command=self.traintest)
        self.button3.grid(row=11,column=0,pady=10)

        self.text5=ck.CTkTextbox(self.FRAME,state="normal",width=600,height=65)
        self.text5.insert("0.0","Press Train to start. Progress appears in the terminal. When training finishes, restart Angelus to select your model.")
        self.text5.grid(row=12,column=0,pady=10)
        self.text5.configure(state="disabled")

        self.button4=ck.CTkButton(self.FRAME,text="Train",command=self.train)
        self.button4.grid(row=13,column=0,pady=10)

    def model_labels(self):
        labels = [name.strip() for name in self.textbox2.get("1.0", "end").split(",")]
        if any(not label or label in {".", ".."} or any(
            character in label for character in '/\\<>:"|?*\n\r'
        ) for label in labels):
            raise ValueError("Enter valid object names separated by commas.")
        if len(set(labels)) != len(labels):
            raise ValueError("Enter each object name once.")
        return labels

    def train(self):
        try:
            labels = self.model_labels()
            model_name = "model_" + ",".join(labels)
            pretrained = WORKSPACE / "pre-trained-models" / PRETRAINED_MODEL
            pretrained_config = pretrained / "pipeline.config"
            if not pretrained_config.is_file() or not (pretrained / "checkpoint" / "ckpt-0.index").is_file():
                raise FileNotFoundError(f"Extract the Model Zoo checkpoint to {pretrained}. See the README.")

            images = WORKSPACE / "images"
            for split in ("train", "test"):
                if not any((images / split).glob("*.xml")):
                    raise ValueError(f"Add Pascal VOC XML annotations and images to {images / split}.")

            annotations = WORKSPACE / "annotations"
            annotations.mkdir(parents=True, exist_ok=True)
            labelmap = annotations / "label_map.pbtxt"
            mapping = string_int_label_map_pb2.StringIntLabelMap()
            for index, label in enumerate(labels, start=1):
                mapping.item.add(name=label, id=index)
            labelmap.write_text(text_format.MessageToString(mapping), encoding="utf-8")

            for split in ("train", "test"):
                subprocess.run(
                    [
                        sys.executable, str(RUNTIME / "generate_tfrecord.py"),
                        "-x", str(images / split), "-l", str(labelmap),
                        "-o", str(annotations / f"{split}.record"),
                    ],
                    check=True,
                )

            model_dir = WORKSPACE / "models" / model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            config_path = model_dir / "pipeline.config"
            config = pipeline_pb2.TrainEvalPipelineConfig()
            text_format.Merge(pretrained_config.read_text(encoding="utf-8"), config)
            config.model.ssd.num_classes = len(labels)
            config.train_config.batch_size = 4
            config.train_config.fine_tune_checkpoint = str(pretrained / "checkpoint" / "ckpt-0")
            config.train_config.fine_tune_checkpoint_type = "detection"
            for reader, split in ((config.train_input_reader, "train"), (config.eval_input_reader[0], "test")):
                reader.label_map_path = str(labelmap)
                reader.tf_record_input_reader.input_path[:] = [str(annotations / f"{split}.record")]
            config_path.write_text(text_format.MessageToString(config), encoding="utf-8")

            subprocess.run(
                [
                    sys.executable, "-m", "object_detection.model_main_tf2",
                    f"--model_dir={model_dir}", f"--pipeline_config_path={config_path}",
                    "--num_train_steps=4000", "--checkpoint_every_n=1000",
                ],
                check=True,
            )
            if tf.train.latest_checkpoint(str(model_dir)) is None:
                raise ValueError(f"Training did not produce a checkpoint in {model_dir}.")
            destination = MODELS / model_name
            destination.mkdir(parents=True, exist_ok=True)
            shutil.copy2(labelmap, destination)
            shutil.copy2(config_path, destination)
            shutil.copy2(model_dir / "checkpoint", destination)
            for checkpoint_file in model_dir.glob("ckpt-*"):
                shutil.copy2(checkpoint_file, destination)
            messagebox.showinfo("Training complete", "Restart Angelus to select the new model.", parent=self)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            messagebox.showerror("Training failed", str(error), parent=self)

    def traintest(self):
        images = WORKSPACE / "images"
        for split in ("train", "test"):
            (images / split).mkdir(parents=True, exist_ok=True)
        open_folder(images)

    def loadimg(self):
        img = Image.open("image2.png")
        img = img.resize((200, 100), Image.Resampling.LANCZOS)
        self.img_tk = ImageTk.PhotoImage(master=self.Cav1,image=img)
        self.Cav1.img = self.img_tk
        self.Cav1.create_image(0, 0, anchor=tk.NW, image=self.img_tk)

        img = Image.open("image1.png")
        img = img.resize((200, 100), Image.Resampling.LANCZOS)
        self.img_tk = ImageTk.PhotoImage(master=self.Cav2,image=img)
        self.Cav2.img = self.img_tk
        self.Cav2.create_image(0, 0, anchor=tk.NW, image=self.img_tk)


    def LabelImg(self):
        env = os.environ.copy()
        # OpenCV's bundled Qt plugins are incompatible with PyQt's Qt build.
        opencv_dir = Path(cv2.__file__).parent
        for key in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
            if key in env and opencv_dir in Path(env[key]).parents:
                env.pop(key)
        subprocess.Popen(
            [sys.executable, str(LABELIMG_DIR / "labelImg.py")],
            cwd=LABELIMG_DIR,
            env=env,
        )

    def modelFolder(self):
        try:
            labels = self.model_labels()
            collected = WORKSPACE / "images" / "collectedimages"
            for label in labels:
                (collected / label).mkdir(parents=True, exist_ok=True)
            open_folder(collected)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open the dataset folder", str(error), parent=self)


class MainApp(ck.CTk):
    def  __init__(self):
        super().__init__()
        self.title("Angelus")
        self.geometry("900x700")
        self.c=0
        self.startB=False

        self.vid = None
        self.grid_columnconfigure(0,weight=1)

        self.canvas=ck.CTkCanvas(self,width=600,height=400)
        self.canvas.grid(row=0,column=0,padx=20,pady=20)

        self.modelFrame=ck.CTkFrame(self)
        self.modelFrame.grid(row=1,column=0)
        self.modelFrame.grid_rowconfigure(0,weight=1)
        self.modelFrame.configure(fg_color="transparent")

        model_names = sorted(
            model.name for model in MODELS.iterdir()
            if model.is_dir() and (model / "pipeline.config").is_file()
            and (model / "label_map.pbtxt").is_file()
        ) if MODELS.is_dir() else []
        self.combobox=ck.CTkComboBox(self.modelFrame,values=model_names,command=self.SetModel,state="readonly")
        self.combobox.grid(row=0,column=0,padx=(10,140))

        self.ModelText = "model harrow" if "model harrow" in model_names else next(iter(model_names), "")
        self.combobox.set(self.ModelText)
        self.label=ck.CTkLabel(self.modelFrame,text="Selected: "+(self.ModelText or "No models"),font=("Roboto",20))
        self.label.grid(row=0,column=1,pady=20,padx=(140,10))

        self.button=ck.CTkButton(self,text="Start",command=self.start)
        self.button.grid(row=2,column=0,pady=20)

        self.buttonFrame=ck.CTkFrame(self)
        self.buttonFrame.grid(row=3,pady=50)
        self.buttonFrame.grid_rowconfigure(0,weight=1)
        self.buttonFrame.configure(fg_color="transparent")

        self.Tbutton=ck.CTkButton(self.buttonFrame,text="Make your own model",command=self.new)
        self.Tbutton.grid(row=0,column=0,pady=5,padx=(10,250))

        self.Sbutton=ck.CTkButton(self.buttonFrame,text="Stop",command=self.stop,state="disabled")
        self.Sbutton.grid(row=0,column=1,pady=5,padx=(250,10))
        self.updateFrame()
    def start(self):
        if not self.ModelText:
            messagebox.showinfo("No model selected", "Add a model as described in the README or train one.", parent=self)
            return
        model_dir = MODELS / self.ModelText
        self.checkpoint = tf.train.latest_checkpoint(str(model_dir))
        if self.checkpoint is None and (model_dir / "ckpt-5.index").is_file():
            self.checkpoint = str(model_dir / "ckpt-5")
        if self.checkpoint is None:
            messagebox.showerror("Checkpoint not found", f"No TensorFlow checkpoint in {model_dir}.", parent=self)
            return

        for device in (1, 0):
            self.vid = cv2.VideoCapture(device)
            if self.vid.isOpened():
                break
            self.vid.release()
        else:
            messagebox.showerror("Camera unavailable", "Connect a camera and allow camera access.", parent=self)
            return

        self.Sbutton.configure(state="normal")
        self.button.configure(state="disabled")
        self.c=1
        self.startB=True
        self.updateFrame()

    def stop(self):
        self.startB=False
        if self.vid is not None:
            self.vid.release()
        self.Sbutton.configure(state="disabled")
        self.button.configure(state="normal")

    def SetModel(self,choice):
        self.ModelText=choice
        self.label.configure(text="Selected: "+self.ModelText)

    @tf.function
    def detect_fn(self,image):
        print(image.shape)
        if len(image.shape) == 1:
            print("Received image with one dimension. Skipping detection.")
            return None
        image, shapes = self.detection_model.preprocess(image)
        prediction_dict = self.detection_model.predict(image, shapes)
        detections = self.detection_model.postprocess(prediction_dict, shapes)
        return detections
    def updateFrame(self):
        if(self.c==1):
            model_dir = MODELS / self.ModelText
            self.configs = config_util.get_configs_from_pipeline_file(str(model_dir / "pipeline.config"))
            self.detection_model = model_builder.build(model_config=self.configs['model'], is_training=False)

            self.ckpt = tf.compat.v2.train.Checkpoint(model=self.detection_model)
            self.ckpt.restore(self.checkpoint).expect_partial()

            self.category_index = label_map_util.create_category_index_from_labelmap(str(model_dir / "label_map.pbtxt"))

        if(self.startB==True):
            self.c=self.c+1
            ret, frame = self.vid.read()
            if not ret:
                self.stop()
                messagebox.showerror("Camera unavailable", "Could not read a frame from the camera.", parent=self)
                return
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.image_np = np.array(frame)
            if self.image_np is not None:

                self.input_tensor = tf.convert_to_tensor(np.expand_dims(self.image_np, 0), dtype=tf.float32)
                self.detections = self.detect_fn(self.input_tensor)
                if self.detections is not None:
                    self.num_detections = int(self.detections.pop('num_detections'))
                    self.detections = {key: value[0, :self.num_detections].numpy()
                                  for key, value in self.detections.items()}
                    self.detections['num_detections'] = self.num_detections

                    self.detections['detection_classes'] = self.detections['detection_classes'].astype(np.int64)

                    label_id_offset = 1
                    self.image_np_with_detectionsm = self.image_np.copy()

                    viz_utils.visualize_boxes_and_labels_on_image_array(
                        self.image_np_with_detectionsm,
                        self.detections['detection_boxes'],
                        self.detections['detection_classes'] + label_id_offset,
                        self.detections['detection_scores'],
                        self.category_index,
                        use_normalized_coordinates=True,
                        max_boxes_to_draw=1,
                        min_score_thresh=.6,
                        agnostic_mode=False)

                    img = Image.fromarray(self.image_np_with_detectionsm)
                    img_tk = ImageTk.PhotoImage(image=img)
                    self.canvas.img = img_tk
                    self.canvas.create_image(0, 0, anchor=tk.NW, image=img_tk)
                    self.after(10, self.updateFrame)

    def new(self):
        ck.set_appearance_mode("dark")
        ck.set_default_color_theme("dark-blue")
        app2 = HowApp()
        app2.resizable(False, False)
        app2.mainloop()
if __name__ == "__main__":
    ck.set_appearance_mode("dark")
    ck.set_default_color_theme("dark-blue")
    app = MainApp()
    app.resizable(False, False)
    app.mainloop()
