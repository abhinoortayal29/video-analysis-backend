import gradio as gr
from inference import process_local_video
import json

def predict(video):

    result = process_local_video(video)

    return json.dumps(result, indent=2)

demo = gr.Interface(
    fn=predict,
    inputs=gr.Video(),
    outputs=gr.Textbox()
)

demo.launch()