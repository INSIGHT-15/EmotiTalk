import base64
import mimetypes
import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["NO_PROXY"] = "127.0.0.1,localhost"

import cv2
import gradio as gr
import numpy as np

from camera_processor import CameraProcessor
from conversation_manager import EmotionStateManager
from digital_human_service import DigitalHumanService


PROJECT_ROOT = Path(__file__).resolve().parent
WEIGHT_PATH = PROJECT_ROOT / "model" / "best_model_cnn.pth"
BACKGROUND_PATH = PROJECT_ROOT / "assets" / "background.jpg"


def image_to_data_uri(image_path: Path) -> str:
    """把背景图直接嵌入 CSS，避免 Gradio 本地路径加载失败。"""
    if not image_path.exists():
        raise FileNotFoundError(f"背景图不存在：{image_path}")

    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/jpeg"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


BACKGROUND_DATA_URI = image_to_data_uri(BACKGROUND_PATH)

camera_processor = CameraProcessor(WEIGHT_PATH)
emotion_manager = EmotionStateManager()
digital_human_service = DigitalHumanService(PROJECT_ROOT)


def process_camera_data(frame_data, emotion_state):
    emotion_state = emotion_state or {}

    if not frame_data:
        return gr.update(), emotion_state

    try:
        encoded_data = frame_data.split(",", 1)[-1]
        image_bytes = base64.b64decode(encoded_data)
        image_array = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr_frame = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    except (ValueError, TypeError):
        return gr.update(), emotion_state

    if bgr_frame is None:
        return gr.update(), emotion_state

    rgb_frame = cv2.cvtColor(
        bgr_frame,
        cv2.COLOR_BGR2RGB
    )

    result = camera_processor.process(rgb_frame)

    (
        stable_emotion,
        stable_confidence,
        emotion_state,
        _
    ) = emotion_manager.update(
        result["emotion"],
        result["confidence"],
        emotion_state
    )

    emotion_state["stable_emotion"] = (
        stable_emotion
        or result["emotion"]
        or "unknown"
    )

    emotion_state["stable_confidence"] = float(
        stable_confidence
        or result["confidence"]
        or 0.0
    )

    emotion_state["face_count"] = result["face_count"]

    return result["frame"], emotion_state


def process_voice_input(
    audio_path,
    emotion_state,
    conversation_history
):
    """录音结束后自动运行完整数字人流水线。"""

    history = list(conversation_history or [])
    emotion_state = dict(emotion_state or {})

    if not audio_path:
        return (
            gr.update(),
            history,
            "",
            gr.update(),
        )

    emotion = emotion_state.get(
        "stable_emotion",
        "unknown"
    )

    confidence = float(
        emotion_state.get(
            "stable_confidence",
            0.0
        ) or 0.0
    )
    print(
        "[VOICE] 传给数字人的情绪：",
        emotion,
        "置信度：",
        confidence,
        "完整状态：",
        emotion_state,
    )

    try:
        result = digital_human_service.generate(
            audio_path=audio_path,
            emotion=emotion,
            confidence=confidence,
            history=history,
        )

    except Exception as error:
        error_text = f"处理失败：{type(error).__name__}：{error}"
        print(error_text)
        return (
            gr.update(),
            history,
            error_text,
            gr.update(),
        )

    result_text = (
        f"**识别：** {result['recognized_text']}  \
"
        f"**回复：** {result['reply_text']}"
    )

    print(f"识别：{result['recognized_text']}")
    print(f"回复：{result['reply_text']}")

    return (
        result["video_path"],
        result["history"],
        result_text,
        None,
    )


def clear_camera_emojis():
    """清空摄像头画面中的所有表情粒子。"""
    camera_processor.clear_emojis()
    return gr.update()


CUSTOM_CSS = """
html,
body {
    width: 100% !important;
    min-height: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
}

/* 独立固定背景层，不会被 Gradio 的白色容器盖住 */
#page-background {
    position: fixed !important;
    inset: 0 !important;
    z-index: 0 !important;
    pointer-events: none !important;

    background-image: url("__BACKGROUND_DATA_URI__") !important;
    background-size: cover !important;
    background-position: center center !important;
    background-repeat: no-repeat !important;
}

/* 清除 Gradio 外层默认白色背景 */
gradio-app,
gradio-app > div,
.main,
.wrap,
.gradio-container {
    background: transparent !important;
}

/* 页面内容放在背景层上方 */
.gradio-container {
    position: relative !important;
    z-index: 1 !important;

    max-width: none !important;
    width: 100% !important;
    min-height: 100vh !important;

    margin: 0 !important;
    padding: 20px !important;
}

/* 标题恢复居中 */
#page-title {
    width: 100% !important;
    text-align: center !important;

    margin: 0 0 0px 0 !important;
    padding: 0 !important;

    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}

#page-title > div,
#page-title .prose {
    width: 100% !important;
    text-align: center !important;

    margin: 0 auto !important;
    padding: 0 !important;

    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}

#page-title h1 {
    width: 100% !important;
    margin: 0 auto !important;
    padding: 0 !important;

    text-align: center !important;
    font-family: "Arial Black", sans-serif !important;
    font-size: 42px !important;
    font-weight: 500 !important;
    letter-spacing: 6px !important;
}

/* 自由布局区域不要盖住背景,
只改每个区域自己的 left、top、width、height：
left = 距离左边；top = 距离顶部；width = 宽；height = 高。
*/
#layout-canvas {
    position: relative !important;
    width: 1320px !important;
    height: 610px !important;
    min-height: 610px !important;
    margin: 0 auto !important;
    padding: 0 !important;
    border: none !important;
    overflow: visible !important;
    background: transparent !important;
}

/* 1. 用户摄像头 */
#camera-result {
    position: absolute !important;
    left: 150px !important;
    top: 20px !important;
    width: 650px !important;
    min-width: 650px !important;
    max-width: 650px !important;
    height: 400px !important;
    min-height: 400px !important;
    max-height: 400px !important;
    margin: 0 !important;
    padding: 0 !important;
    border: none !important;
    border-radius: 30px !important;
    overflow: hidden !important;
    background: #111827 !important;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.18) !important;
}

#camera-result .image-container {
    width: 100% !important;
    height: 100% !important;
    min-height: 100% !important;
    max-height: 100% !important;
    border-radius: 30px !important;
    overflow: hidden !important;
    background: #111827 !important;
}

#camera-result img {
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
    border-radius: 30px !important;
    background: #111827 !important;
}

/* 2. 录音区域 */
#voice-input {
    position: absolute !important;
    left: 150px !important;
    top: 450px !important;
    width: 600px !important;
    min-width: 600px !important;
    max-width: 600px !important;
    margin: 0 !important;
    border-radius: 24px !important;
    overflow: hidden !important;
}

/* 2.1 语音识别与回复结果 */
#voice-result {
    position: absolute !important;
    left: 160px !important;
    top: 340px !important;

    width: 600px !important;
    min-width: 600px !important;
    max-width: 600px !important;

    min-height: 70px !important;
    margin: 0 !important;
    padding: 12px 16px !important;

    border-radius: 16px !important;
    background: rgba(255, 255, 255, 0.88) !important;
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.12) !important;

    font-size: 14px !important;
    line-height: 1.6 !important;
    overflow-wrap: anywhere !important;
}

/* 3. 启动摄像头按钮 */
#open-camera-button {
    position: absolute !important;
    left: 1010px !important;
    top: 30px !important;
    width: 150px !important;
    min-width: 150px !important;
    height: 46px !important;
    margin: 0 !important;
    border-radius: 16px !important;
    background: #9CD0EE !important;
}

/* 4. 开始识别按钮 */
#start-detect-button {
    position: absolute !important;
    left: 1010px !important;
    top: 90px !important;
    width: 150px !important;
    min-width: 150px !important;
    height: 46px !important;
    margin: 0 !important;
    border-radius: 16px !important;
    background: #f4c542 !important;
    border: 1px solid #f4c542 !important;
    color: #222222 !important;
}

#start-detect-button:hover {
    background: #e5b82f !important;
    border-color: #e5b82f !important;
}

#start-detect-button:active {
    background: #d9aa20 !important;
    border-color: #d9aa20 !important;
    transform: scale(0.98) !important;
}

/* 4.1 清理表情图标 */
#clear-emoji-button {
    position: absolute !important;
    left: 750px !important;
    top: 35px !important;

    width: 34px !important;
    min-width: 34px !important;
    max-width: 34px !important;

    height: 34px !important;
    min-height: 34px !important;
    max-height: 34px !important;

    margin: 0 !important;
    padding: 0 !important;

    border: none !important;
    border-radius: 50% !important;
    background: transparent !important;
    box-shadow: none !important;

    font-size: 22px !important;
    line-height: 34px !important;
    color: inherit !important;
}

#clear-emoji-button:hover {
    background: rgba(255, 255, 255, 0.35) !important;
    border: none !important;
    transform: scale(1.08) !important;
}

#clear-emoji-button:active {
    background: rgba(255, 255, 255, 0.50) !important;
    transform: scale(0.96) !important;
}

/* 5. 数字人视频 */
#digital-human-player {
    position: absolute !important;
    left: 760px !important;
    top: 150px !important;
    width: 400px !important;
    min-width: 400px !important;
    max-width: 400px !important;
    height: 400px !important;
    min-height: 400px !important;
    max-height: 400px !important;
    margin: 0 !important;
    padding: 0 !important;
    border: none !important;
    border-radius: 26px !important;
    overflow: hidden !important;
    background: #111827 !important;
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.20) !important;
}

#digital-human-player video {
    display: block !important;
    width: 100% !important;
    height: 100% !important;
    object-fit: contain !important;
    object-position: center center !important;
    background: #111827 !important;
    border-radius: 26px !important;
}

#camera-frame-bridge {
    position: fixed !important;
    left: -10000px !important;
    top: 0 !important;
    width: 1px !important;
    height: 1px !important;
    opacity: 0.01 !important;
    overflow: hidden !important;
}

footer { display: none !important; }

@media (max-width: 900px) {
    .gradio-container { padding: 14px !important; }

    #layout-canvas {
        position: static !important;
        width: 100% !important;
        height: auto !important;
        min-height: 0 !important;
        display: flex !important;
        flex-direction: column !important;
        gap: 18px !important;
    }

    #camera-result,
    #voice-input,
    #voice-result,
    #open-camera-button,
    #start-detect-button,
    #clear-emoji-button,
    #digital-human-player {
        position: static !important;
        left: auto !important;
        top: auto !important;
        width: 100% !important;
        min-width: 0 !important;
        max-width: 100% !important;
        margin: 0 !important;
    }

    #camera-result {
        height: 360px !important;
        min-height: 360px !important;
        max-height: 360px !important;
    }

    #digital-human-player {
        height: 360px !important;
        min-height: 360px !important;
        max-height: 360px !important;
    }
}
""".replace("__BACKGROUND_DATA_URI__", BACKGROUND_DATA_URI)

OPEN_CAMERA_JS = """
async () => {
    try {
        if (
            window.emotionCameraStream &&
            window.emotionCameraStream.active
        ) {
            return [];
        }

        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: "user"
            },
            audio: false
        });

        let video = document.getElementById(
            "emotion-camera-video"
        );

        if (!video) {
            video = document.createElement("video");

            video.id = "emotion-camera-video";
            video.autoplay = true;
            video.muted = true;
            video.playsInline = true;

            video.style.position = "fixed";
            video.style.left = "-10000px";
            video.style.top = "0";
            video.style.width = "640px";
            video.style.height = "480px";

            document.body.appendChild(video);
        }

        video.srcObject = stream;
        await video.play();

        window.emotionCameraStream = stream;
        window.emotionCameraVideo = video;

        return [];
    } catch (error) {
        alert("无法打开摄像头，请检查浏览器摄像头权限。");
        return [];
    }
}
"""

START_DETECTION_JS = """
() => {
    const video = window.emotionCameraVideo;
    const stream = window.emotionCameraStream;

    if (!video || !stream || !stream.active) {
        alert("请先启动摄像头。");
        return [];
    }

    if (window.emotionCaptureTimer) {
        clearInterval(window.emotionCaptureTimer);
    }

    let canvas = document.getElementById(
        "emotion-camera-canvas"
    );

    if (!canvas) {
        canvas = document.createElement("canvas");

        canvas.id = "emotion-camera-canvas";
        canvas.style.position = "fixed";
        canvas.style.left = "-10000px";
        canvas.style.top = "0";

        document.body.appendChild(canvas);
    }

    canvas.width = 640;
    canvas.height = 480;

    const context = canvas.getContext(
        "2d",
        { alpha: false }
    );

    const sendFrame = () => {
        if (
            video.readyState < 2 ||
            video.videoWidth === 0 ||
            video.videoHeight === 0
        ) {
            return;
        }

        context.drawImage(
            video,
            0,
            0,
            canvas.width,
            canvas.height
        );

        const frameData = canvas.toDataURL(
            "image/jpeg",
            0.7
        );

        const bridge =
            document.querySelector(
                "#camera-frame-bridge textarea"
            )
            ||
            document.querySelector(
                "#camera-frame-bridge input"
            );

        if (!bridge) {
            return;
        }

        const prototype =
            bridge.tagName === "TEXTAREA"
                ? HTMLTextAreaElement.prototype
                : HTMLInputElement.prototype;

        const setter = Object.getOwnPropertyDescriptor(
            prototype,
            "value"
        ).set;

        setter.call(bridge, frameData);

        bridge.dispatchEvent(
            new Event(
                "input",
                { bubbles: true }
            )
        );

        bridge.dispatchEvent(
            new Event(
                "change",
                { bubbles: true }
            )
        );
    };

    sendFrame();

    window.emotionCaptureTimer = setInterval(
        sendFrame,
        250
    );

    return [];
}
"""


with gr.Blocks(
    title="EMOTION",
    css=CUSTOM_CSS
) as demo:
    emotion_state = gr.State({})
    conversation_history = gr.State([])

    gr.HTML(
        "<div id='page-background'></div>"
    )

    gr.Markdown(
        "# EmotiTalk",
        elem_id="page-title"
    )

    frame_bridge = gr.Textbox(
        value="",
        show_label=False,
        elem_id="camera-frame-bridge"
    )

    # 所有可见组件直接放在自由布局画布中，不再分左右大板块。
    with gr.Column(elem_id="layout-canvas"):
        camera_output = gr.Image(
            show_label=False,
            type="numpy",
            interactive=False,
            height=430,
            width=760,
            show_download_button=False,
            show_fullscreen_button=False,
            elem_id="camera-result"
        )

        voice_input = gr.Audio(
            sources=["microphone"],
            type="filepath",
            label="语音输入",
            elem_id="voice-input"
        )

        voice_result = gr.Markdown(
            value="",
            elem_id="voice-result"
        )

        open_camera_button = gr.Button(
            "启动摄像头",
            size="sm",
            variant="secondary",
            elem_id="open-camera-button"
        )

        start_detect_button = gr.Button(
            "开始识别",
            size="sm",
            variant="primary",
            elem_id="start-detect-button"
        )

        clear_emoji_button = gr.Button(
            "🗑️",
            size="sm",
            variant="secondary",
            elem_id="clear-emoji-button"
        )

        digital_human_output = gr.Video(
            value=None,
            height=400,
            width=400,
            show_label=False,
            autoplay=True,
            loop=False,
            interactive=False,
            show_download_button=False,
            elem_id="digital-human-player"
        )

    open_camera_button.click(
        fn=None,
        inputs=None,
        outputs=None,
        queue=False,
        js=OPEN_CAMERA_JS
    )

    start_detect_button.click(
        fn=None,
        inputs=None,
        outputs=None,
        queue=False,
        js=START_DETECTION_JS
    )

    clear_emoji_button.click(
        fn=clear_camera_emojis,
        inputs=None,
        outputs=camera_output,
        queue=False,
        show_progress="hidden"
    )

    frame_bridge.input(
        fn=process_camera_data,
        inputs=[
            frame_bridge,
            emotion_state
        ],
        outputs=[
            camera_output,
            emotion_state
        ],
        concurrency_limit=1,
        show_progress="hidden"
    )

    # Gradio 新版本使用 stop_recording；旧版本回退到 change。
    voice_event = getattr(
        voice_input,
        "stop_recording",
        voice_input.change
    )

    voice_event(
        fn=process_voice_input,
        inputs=[
            voice_input,
            emotion_state,
            conversation_history
        ],
        outputs=[
            digital_human_output,
            conversation_history,
            voice_result,
            voice_input
        ],
        concurrency_limit=1,
        show_progress="full"
    )


if __name__ == "__main__":
    demo.queue(
        default_concurrency_limit=1,
        max_size=2
    )

    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        inbrowser=False
    )