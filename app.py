import os
import cv2
import numpy as np
import torch
import timm
import gradio as gr
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'
NAMES = ['REAL', 'FAKE']
HERE = os.path.dirname(os.path.abspath(__file__))
IMG_PATH = os.path.join(HERE, 'best_image_model.pth')
VID_PATH = os.path.join(HERE, 'best_video_model.pth')


def load_model(path):
    m = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2).to(device)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.eval()


eval_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class GradCAM:
    def __init__(self, model):
        self.model, self.acts, self.grads = model, None, None
        model.conv_head.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self.acts = out.detach()
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, 'grads', g.detach()))

    def __call__(self, x, cls):
        self.model.zero_grad()
        out = self.model(x)
        out[0, cls].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / (cam.max() + 1e-8)).cpu().numpy()


img_model = load_model(IMG_PATH)
vid_model = load_model(VID_PATH)
img_cam = GradCAM(img_model)
vid_cam = GradCAM(vid_model)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def find_face(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    det = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(det) == 0:
        return None
    return max(det, key=lambda b: b[2] * b[3])


def crop_face(rgb):
    box = find_face(rgb)
    if box is None:
        return Image.fromarray(rgb).resize((224, 224))
    x, y, w, h = box
    m = int(0.2 * w)
    x1, y1 = max(x - m, 0), max(y - m, 0)
    x2, y2 = min(x + w + m, rgb.shape[1]), min(y + h + m, rgb.shape[0])
    return Image.fromarray(rgb[y1:y2, x1:x2]).resize((224, 224))


def explain(model, cam, face):
    t = eval_tf(face).unsqueeze(0).to(device)
    with torch.no_grad():
        p = torch.softmax(model(t), 1)[0].cpu()
    pred = int(p.argmax())
    hm = cam(t, pred)
    rgb = np.array(face).astype(np.float32) / 255.0
    heat = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB) / 255.0
    overlay = np.uint8(255 * np.clip(0.5 * heat + 0.5 * rgb, 0, 1))
    return pred, float(p[1]), overlay


def analyze_image(img):
    if img is None:
        return "Please upload an image.", None
    rgb = np.array(Image.fromarray(img).convert('RGB'))
    pred, p_fake, overlay = explain(img_model, img_cam, crop_face(rgb))
    text = (f"Prediction: {NAMES[pred]}\n"
            f"Fake probability: {p_fake:.1%}\n\n"
            "Red/yellow areas are the regions that influenced the decision most.")
    return text, overlay


def analyze_video(path, n_frames=16):
    if path is None:
        return "Please upload a video.", []
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    faces, probs = [], []
    for i in np.linspace(0, max(total - 1, 0), n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if find_face(rgb) is None:
            continue
        face = crop_face(rgb)
        with torch.no_grad():
            p = torch.softmax(vid_model(eval_tf(face).unsqueeze(0).to(device)), 1)[0, 1].item()
        faces.append(face)
        probs.append(p)
    cap.release()
    if not probs:
        return "No face detected in the video.", []
    score = float(np.mean(probs))
    gallery = []
    for idx in np.argsort(probs)[::-1][:4]:
        pred, p_fake, overlay = explain(vid_model, vid_cam, faces[idx])
        gallery.append((overlay, f"Frame {idx+1}: {NAMES[pred]} (fake prob {p_fake:.2f})"))
    label = 'FAKE' if score > 0.5 else 'REAL'
    text = (f"Video prediction: {label}\n"
            f"Average fake probability: {score:.1%} over {len(probs)} frames\n\n"
            "Showing the 4 most suspicious frames with Grad-CAM heatmaps.")
    return text, gallery


with gr.Blocks(title="Explainable Deepfake Detection") as demo:
    gr.Markdown("# Explainable Deepfake Detection\n"
                "Upload an image or a video. The system predicts Real/Fake and highlights the regions behind its decision.")
    with gr.Tab("Image"):
        with gr.Row():
            inp_img = gr.Image(label="Upload face image", type="numpy")
            out_img = gr.Image(label="Grad-CAM heatmap")
        out_txt_i = gr.Textbox(label="Result", lines=4)
        gr.Button("Analyze image").click(analyze_image, inp_img, [out_txt_i, out_img])
    with gr.Tab("Video"):
        inp_vid = gr.Video(label="Upload video")
        out_txt_v = gr.Textbox(label="Result", lines=4)
        out_gal = gr.Gallery(label="Key frames with heatmaps", columns=4, height=300)
        gr.Button("Analyze video").click(analyze_video, inp_vid, [out_txt_v, out_gal])
    gr.Markdown("*Limitations: trained on small subsets; video accuracy is moderate; audio is not covered yet.*")

demo.launch()