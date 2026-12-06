import os
import threading
import gradio as gr
import torch
from pathlib import Path
from starlette.middleware import Middleware
from utils import (
    store_img, 
    get_points, 
    undo_points, 
    clear_all, 
    run_drag_interface, 
    store_sample,
    load_model,
)
app_theme = gr.themes.Default()
# -------- Based configure for Web GUI -------- #

LENGTH=480 # length of the square area displaying/editing images
DEFAULT_MODEL_PATH = "local_pretrained_models/stable-diffusion-v1-5"
DEFAULT_UNET_PATH  = "local_pretrained_models/LCM_Dreamshaper_v7"
DEFAULT_VAE_PATH   = "default"
DEFAULT_DEPTHANY   = "vitl"
DEFAULT_DEVICE     = torch.device("cuda")
DEFAULT_DTYPE      = torch.float16

# Gradio's queue can wedge when a browser tab disconnects mid-request. The app
# is single-user/single-GPU, so serialize generation in-process instead.
_RUN_LOCK = threading.Lock()

loading_css = """
:root,[data-theme]{
  --background-fill-secondary:#fff;
  --body-background-fill:#fff;
  --panel-background-fill:#fff;
}

#loading_shell{
  min-height:70vh;
  display:flex;
  align-items:center;
  justify-content:center;
}

.loading-card{
  width:min(640px,92vw);
  padding:28px;
  border:1px solid #e5e7eb;
  border-radius:16px;
  box-shadow:0 6px 24px rgba(0,0,0,.06);
  background:#fff;
}

.loading-title{font-size:28px;font-weight:700;color:#111827;margin:0;}
.loading-sub{color:#6b7280;margin:0 0 18px 0;}

.spinner{
  width:56px;height:56px;border-radius:50%;
  border:6px solid #e5e7eb;border-top-color:#2563eb;
  animation:spin 1s linear infinite;margin:10px auto 16px auto;
}
@keyframes spin{to{transform:rotate(360deg);}}

.progress{height:8px;background:#f3f4f6;border-radius:999px;overflow:hidden;margin:8px 0 6px 0;}
.progress .bar{width:40%;height:100%;background:#2563eb;border-radius:999px;animation:indet 1.2s ease-in-out infinite;}
@keyframes indet{
  0%{transform:translateX(-100%);}
  50%{transform:translateX(60%);}
  100%{transform:translateX(120%);}
}

.tip{
  display:flex;gap:10px;align-items:flex-start;padding:10px 12px;background:#f8fafc;
  border:1px dashed #e2e8f0;border-radius:12px;color:#475569;font-size:14px;
}

.loading-footer{color:#94a3b8;font-size:12px;text-align:center;margin-top:10px;}
"""
# ---------------------------------------------- #

with gr.Blocks(theme=app_theme, css=loading_css) as demo:
    mask = gr.State(value=None) # store mask
    selected_points = gr.State([]) # store points
    original_image = gr.State(value=None) # store original input image
    models = gr.State(value=None) 
    
    # ============== Loading ==============
    with gr.Column(visible=True, elem_id="loading_group") as loading_group:
        with gr.Column(elem_id="loading_shell"):
            with gr.Column(elem_classes="loading-card"):
                with gr.Row(elem_classes="loading-headline"):
                    gr.Markdown("<h1 class='loading-title'>Official Implementation of GeoDrag</h1>")
                gr.Markdown("<p class='loading-sub'>Booting up models & warming GPU…</p>")
                gr.HTML("<div class='spinner'></div>")  
                gr.HTML("<div class='progress'><div class='bar'></div></div>")  

                status_md = gr.Markdown("Loading models, please wait a moment……")

                gr.HTML("""
                <div class="tip">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M12 8v4" stroke="#2563eb" stroke-width="2" stroke-linecap="round"/><circle cx="12" cy="16" r="1.2" fill="#2563eb"/></svg>
                <div>
                    <div><strong>Tip:</strong> The first load will download/initialize weights, which may take a bit longer; subsequent sessions will be faster. </div>
                </div>
                </div>
                """)

                gr.Markdown("<div class='loading-footer'>If this screen persists unusually long, check console logs.</div>")

    with gr.Column(visible=False, elem_id="main_group") as main_group:
        # ------------ layout definition ------------ #
        with gr.Row():
            gr.Markdown("""
            # Official Implementation of GeoDrag
            """)
        # ------------------------------------------- #
        
        with gr.Row():
            with gr.Column(scale=1, elem_classes="up-pane"):
                with gr.Accordion("⚙️ Settings", open=False):
                    with gr.Tabs():
                        with gr.Tab("Drag Config"):
                            with gr.Row():
                                inversion_strength = gr.Slider(0, 1.0,
                                    value=0.7,
                                    label="inversion strength",
                                    info="The latent at [inversion-strength * total-sampling-steps] is optimized for dragging.")
                                n_inference_step = gr.Slider(0, 1000,
                                    value=10,
                                    label="inference step",
                                    info="The latent at [inversion-strength * total-sampling-steps] is optimized for dragging.")
                                fill_model = gr.Radio(choices=["0", "random", "interpolation", "ori"], value="interpolation", label="Latent fill model",
                                    info="The model to fill the NULL region after relocation.")
                                interpolation_model = gr.Radio(choices=["dynamic", "static"], value="dynamic", label="Interpolation model",
                                    info="The interpolation model after relocation.")
                                relocation_model = gr.Radio(choices=["first-win", "last-win", "mean-merge", "softmax-merge"], value="first-win", label="Relocation model",
                                    info="The relocation model to use.")
                            with gr.Row():
                                gamma_ratio = gr.Number(value=1.0, label="Gamma ratio", precision=None)
                                alpha = gr.Number(value=1.0, label="Alpha", precision=None)
                                beta = gr.Number(value=1.0, label="Beta", precision=None)
                                upper_scale = gr.Number(value=5, label="Upper scale", precision=None)
                                lower_scale = gr.Number(value=0, label="Lower scale", precision=None)
                                eta = gr.Number(value=0.0, label="Eta", precision=None)
                                points_scale = gr.Number(value=1.0, label="Points scale", precision=None)
                                guidance_scale = gr.Number(value=1.0, label="Guidance scale", precision=None)
                                tau = gr.Number(value=1.0, label="Tau", precision=None)
                            with gr.Row():
                                partition_mode = gr.Radio(choices=["absolute", "full_mask_hard", "fusion"], value="absolute", label="Partition mode",
                                    info="absolute: paper hard partition; full_mask_hard: full-mask fields + nearest one-hot; fusion: distance/depth-weighted blend.")
                                fusion_power = gr.Number(value=2.0, label="Fusion power", precision=None)
                                fusion_depth_mode = gr.Radio(choices=["none", "similarity"], value="none", label="Fusion depth mode",
                                    info="similarity: exp(-lambda*|depth(x)-depth(handle)|) gate.")
                                fusion_depth_lambda = gr.Number(value=0.0, label="Fusion depth lambda", precision=None)
                                depth_weight = gr.Slider(0.0, 8.0, value=4.0, step=0.5, label="Depth weight (absolute)",
                                    info="Only for partition_mode=absolute. 0 = paper baseline; >0 = depth-aware Dijkstra.")

                        with gr.Tab("Base Model Config"):
                            with gr.Row():
                                local_models_dir = Path('local_pretrained_models')
                                local_models_dir.mkdir(exist_ok=True, parents=True)
                                local_models_choice = \
                                    [os.path.join(local_models_dir,d) for d in os.listdir(local_models_dir) if os.path.isdir(os.path.join(local_models_dir,d))]
                                model_path = gr.Dropdown(value=DEFAULT_MODEL_PATH,
                                    label="Diffusion Model Path",
                                    choices=[
                                        DEFAULT_MODEL_PATH,
                                        "runwayml/stable-diffusion-v1-5",
                                        "gsdf/Counterfeit-V2.5",
                                        "stablediffusionapi/anything-v5",
                                        "SG161222/Realistic_Vision_V2.0",
                                    ] + local_models_choice
                                )
                                unet_path = gr.Dropdown(value=DEFAULT_UNET_PATH,
                                    label="UNet choice",
                                    choices=[DEFAULT_UNET_PATH, "SimianLuo/LCM_Dreamshaper_v7"] + local_models_choice
                                )
                                vae_path = gr.Dropdown(value="default",
                                    label="VAE choice",
                                    choices=["default",
                                    "stabilityai/sd-vae-ft-mse"] + local_models_choice
                                )
                                depthanythingv2 = gr.Dropdown(value="vitl",
                                    label="Depth Predictor choice",
                                    choices=["vitl", "vitg", "vitb"]
                                )
                                load_model_button = gr.Button("Reload Model")
        # ------------ Drag ------------ #
        with gr.Tab(label="Editing Image"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("""<p style="text-align: center; font-size: 20px">Choose Region</p>""")
                    canvas = gr.Image(type="numpy", tool="sketch", label="Draw Mask",
                        show_label=True, height=LENGTH, width=LENGTH) # for mask painting
                with gr.Column():
                    gr.Markdown("""<p style="text-align: center; font-size: 20px">Click Points</p>""")
                    input_image = gr.Image(type="numpy", label="Click Points",
                        show_label=True, height=LENGTH, width=LENGTH, interactive=False) # for points clicking
                with gr.Column():
                    gr.Markdown("""<p style="text-align: center; font-size: 20px">Editing Results</p>""")
                    output_image = gr.Image(type="numpy", label="Editing Results",
                        show_label=True, height=LENGTH, width=LENGTH, interactive=False)
                    
            with gr.Row():
                undo_button = gr.Button("Undo point")
                run_button = gr.Button("Run")
                clear_all_button = gr.Button("Clear All")
            with gr.Accordion("Pixel Motion Distance Field", open=True):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("""<p style="text-align: center; font-size: 20px">Displacement of Each Pixel</p>""")
                        flow_image = gr.Image(type="numpy", label="Motion Distance Field",
                            show_label=True, height=LENGTH, width=LENGTH, interactive=False)
                        gr.Markdown(
                            "<p style='text-align:center;color:#6b7280;font-size:13px'>"
                            "Heatmap: how far each pixel is dragged, in image pixels. "
                            "Arrows: drag direction (true pixel length). "
                            "Only the masked region is intended to move.</p>"
                        )
            with gr.Accordion("LoRA (Optional)", open=False):
                with gr.Row():
                    prompt = gr.Textbox(label="Prompt", info='Text prompt for the model')
                    lora_path = gr.Textbox(value="./lora", label="LoRA path", info="Path to save LoRA model")
                    train_lora_button = gr.Button("Train LoRA (optional)")
                    lora_status_bar = gr.Textbox(label="display LoRA training status", info="Training status of LoRA model")
                    lora_path = gr.Textbox(value=None, label="Which LoRA to use", info="Path to the trained LoRA model")
                with gr.Row():
                    lora_step = gr.Number(value=80, label="LoRA training steps", precision=0)
                    lora_lr = gr.Number(value=0.0005, label="LoRA learning rate")
                    lora_batch_size = gr.Number(value=4, label="LoRA batch size", precision=0)
                    lora_rank = gr.Number(value=16, label="LoRA rank", precision=0)
        with gr.Tab(label="Make Sample"):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("""<p style="text-align: center; font-size: 20px">Choose Region</p>""")
                    canvas_sample = gr.Image(type="numpy", tool="sketch", label="Draw Mask",
                        show_label=True) # for mask painting
                with gr.Column():
                    gr.Markdown("""<p style="text-align: center; font-size: 20px">Click Points</p>""")
                    input_image_sample = gr.Image(type="numpy", label="Click Points",
                        show_label=True, interactive=False) # for points clicking
            with gr.Row(equal_height=True):
                save_dir = gr.Textbox(value="./sample", label="Sample save path")
                save_button = gr.Button("Save")
    # ------------ Trigger ------------ #
    canvas.edit(
        store_img,
        [canvas],
        [original_image, selected_points, input_image, mask]
    )
    canvas_sample.edit(
        store_img,
        [canvas_sample],
        [original_image, selected_points, input_image_sample, mask]
    )
    
    input_image.select(
        get_points,
        [input_image, selected_points],
        [input_image],
    )
    input_image_sample.select(
        get_points,
        [input_image_sample, selected_points],
        [input_image_sample],
    )


    undo_button.click(
        undo_points,
        [original_image, mask],
        [input_image, selected_points]
    )
    clear_all_button.click(
        clear_all,
        [gr.Number(value=LENGTH, visible=False, precision=0)],
        [canvas,
        input_image,
        output_image,
        selected_points,
        original_image,
        mask,
        flow_image]
    )
    
    def run_guard(models_obj, *rest):
        if models_obj is None:
            raise gr.Error("Model not ready yet. Please wait for loading to finish.")
        with _RUN_LOCK:
            return run_drag_interface(models_obj, *rest)

    run_button.click(
        run_guard,
        [models,
         original_image,
         input_image,
         mask,
         prompt,
         selected_points,
         model_path,
         unet_path,
         vae_path,
         depthanythingv2,
         inversion_strength,
         n_inference_step,
         gamma_ratio,
         upper_scale,
         lower_scale,
         alpha,
         beta,
         eta,
         tau,
         points_scale,
         guidance_scale,
         fill_model,
         interpolation_model,
         relocation_model,
         partition_mode,
         fusion_power,
         fusion_depth_mode,
         fusion_depth_lambda,
         depth_weight,
         lora_path,
         gr.State(DEFAULT_DEVICE)
        ],
        [output_image, flow_image]
    )
    
    save_button.click(
        store_sample,
        [canvas, save_dir, selected_points, prompt],
        []
    )
    
    
    def startup_load(model_path_v, unet_path_v, vae_path_v, depth_v, device_v, dtype_v):
        try:
            mdls = load_model(model_path_v, unet_path_v, vae_path_v, depth_v, device_v, dtype_v)

            return (
                mdls,
                gr.update(value="✅ The model has finished loading!"),
                gr.update(visible=False), 
                gr.update(visible=True), 
            )

        except Exception as e:
            import traceback
            tb = traceback.format_exc()

            error_html = f"""
            ❌  Model loading failed! 
           
           
            {tb}
           
            """
            return (
                gr.update(value=None),
                gr.update(value=error_html),  
                gr.update(visible=True),      
                gr.update(visible=False),    
            )
        
    demo.load(
        startup_load,
        inputs=[  
            gr.State(DEFAULT_MODEL_PATH),
            gr.State(DEFAULT_UNET_PATH),
            gr.State(DEFAULT_VAE_PATH),
            gr.State(DEFAULT_DEPTHANY),
            gr.State(DEFAULT_DEVICE),
            gr.State(DEFAULT_DTYPE),
        ],
        outputs=[models, status_md, loading_group, main_group]
    )
    
    def reload_and_notify(model_path_v, unet_path_v, vae_path_v, depth_v, device_v, dtype_v):
        yield (
            gr.update(value="Reloading the model……"),
            None,
            gr.update(visible=True),
            gr.update(visible=False)
        )
        mdls = load_model(model_path_v, unet_path_v, vae_path_v, depth_v, device_v, dtype_v, force=True)
        yield (
            gr.update(value="The model has been reloaded!"), 
            mdls,
            gr.update(visible=False), 
            gr.update(visible=True),
        )


    load_model_button.click(
        reload_and_notify,
        inputs=[model_path, unet_path, vae_path, depthanythingv2, gr.State(DEFAULT_DEVICE), gr.State(DEFAULT_DTYPE)],
        outputs=[status_md, models, loading_group, main_group]
    )

class _RootPathMiddleware:
    """Support being served under an external reverse-proxy path prefix.

    Gradio's frontend builds its queue WebSocket URL from the ASGI ``root_path``
    reported in the page config. Behind a path-prefix proxy (e.g. the PAI DSW
    gateway at /dsw-<id>/ide/proxy/<port>/) that value is empty, so the browser
    connects to ``wss://<host>/queue/join`` and the UI spins forever. This
    middleware records the prefix as ``root_path`` and also strips it from
    inbound paths, so it works whether or not the proxy keeps the prefix.
    """

    def __init__(self, app, prefix: str):
        self.app = app
        self.prefix = prefix.rstrip("/")

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket") and self.prefix:
            scope = dict(scope)
            path = scope.get("path", "")
            if path == self.prefix or path.startswith(self.prefix + "/"):
                scope["path"] = path[len(self.prefix):] or "/"
                raw = scope.get("raw_path")
                if raw:
                    scope["raw_path"] = raw[len(self.prefix.encode()):] or b"/"
            scope["root_path"] = self.prefix
        await self.app(scope, receive, send)


_server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
_root_path = os.environ.get("GRADIO_ROOT_PATH", "").rstrip("/")
if not _root_path and os.environ.get("JUPYTER_NAME"):
    # PAI DSW gateway pattern, e.g. /dsw-957274/ide/proxy/7860
    _root_path = "/{}/ide/proxy/{}".format(os.environ["JUPYTER_NAME"], _server_port)

# No demo.queue(): Gradio 3.41's single worker can wedge on a disconnected
# browser tab. _RUN_LOCK serializes generation instead.
demo.launch(
    server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
    server_port=_server_port,
    root_path=_root_path,
    app_kwargs={
        "middleware": [Middleware(_RootPathMiddleware, prefix=_root_path)]
    } if _root_path else None,
)