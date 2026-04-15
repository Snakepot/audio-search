import gradio as gr
import os
from clap_search import AudioSearchEngine

engine = AudioSearchEngine()
engine.load_index("audio_index.pt")


def search(query, top_k):
    if not query.strip():
        return "请输入搜索关键词"

    results = engine.search(query, top_k=int(top_k))

    output = f"查询：'{query}'\n\n"
    for r in results:
        bar = "█" * int(max(r["score"], 0) * 20)
        output += f"{r['rank']}. {r['file']}\n"
        output += f"   相似度：{r['score']:.3f}  {bar}\n\n"

    # 返回排名第一的音频供直接播放
    top_path = results[0]["path"] if results else None
    return output, top_path


def reindex(audio_dir):
    if not os.path.isdir(audio_dir):
        return "目录不存在，请检查路径"
    engine.index(audio_dir)
    engine.save_index("audio_index.pt")
    return f"索引完成，共 {len(engine.audio_paths)} 个文件"


with gr.Blocks(title="Audio Search") as demo:
    gr.Markdown("# Audio Search\n以文搜音——输入文字描述，找到最匹配的音频")

    with gr.Tab("搜索"):
        with gr.Row():
            query_input = gr.Textbox(
                label="搜索描述",
                placeholder="例如：下雨声、人说话、电子音乐...",
            )
            top_k = gr.Slider(1, 10, value=3, step=1, label="返回数量")
        search_btn = gr.Button("搜索")
        result_text = gr.Textbox(label="搜索结果", lines=10)
        audio_player = gr.Audio(label="最匹配的音频", type="filepath")
        search_btn.click(
            fn=search,
            inputs=[query_input, top_k],
            outputs=[result_text, audio_player]
        )

    with gr.Tab("建立索引"):
        dir_input = gr.Textbox(
            label="音频目录路径",
            placeholder=r"例如：E:\sound\meeting",
        )
        index_btn = gr.Button("开始索引")
        index_result = gr.Textbox(label="结果")
        index_btn.click(fn=reindex, inputs=[dir_input], outputs=[index_result])

if __name__ == "__main__":
    demo.launch(allowed_paths=[r"E:\sound\meeting", r"E:\sound"])