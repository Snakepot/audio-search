import torch
import torch.nn.functional as F
import librosa
import numpy as np
import os
import json
from transformers import ClapModel, ClapProcessor

HF_MODEL = "laion/larger_clap_general"


class AudioSearchEngine:
    def __init__(self):
        print("加载 CLAP 模型...")
        self.model = ClapModel.from_pretrained(HF_MODEL)
        self.processor = ClapProcessor.from_pretrained(HF_MODEL)
        self.model.eval()

        # 音频库：存储文件路径和对应的向量
        self.audio_paths = []
        self.audio_embeddings = None
        print("模型加载完成")

    def _get_audio_embedding(self, audio_path: str) -> torch.Tensor:
        audio, _ = librosa.load(audio_path, sr=48000, mono=True)
        inputs = self.processor(
            audio=audio,
            sampling_rate=48000,
            return_tensors="pt",
            padding=True
        )
        with torch.no_grad():
            emb = self.model.get_audio_features(**inputs).pooler_output
        return F.normalize(emb, dim=-1)

    def _get_text_embedding(self, text: str) -> torch.Tensor:
        inputs = self.processor(
            text=[text],
            return_tensors="pt",
            padding=True
        )
        with torch.no_grad():
            emb = self.model.get_text_features(**inputs).pooler_output
        return F.normalize(emb, dim=-1)

    def index(self, audio_dir: str):
        """扫描目录，建立音频索引"""
        exts = {".wav", ".mp3", ".ogg", ".flac"}
        paths = [
            os.path.join(audio_dir, f)
            for f in os.listdir(audio_dir)
            if os.path.splitext(f)[1].lower() in exts
        ]

        print(f"发现 {len(paths)} 个音频文件，开始建立索引...")
        embeddings = []
        for i, path in enumerate(paths):
            try:
                emb = self._get_audio_embedding(path)
                embeddings.append(emb)
                self.audio_paths.append(path)
                print(f"  [{i + 1}/{len(paths)}] {os.path.basename(path)}")
            except Exception as e:
                print(f"  跳过 {path}: {e}")

        self.audio_embeddings = torch.cat(embeddings, dim=0)
        print(f"索引完成，共 {len(self.audio_paths)} 个文件")

    def search(self, query: str, top_k: int = 3) -> list:
        """输入文字描述，返回最匹配的音频"""
        if self.audio_embeddings is None:
            raise RuntimeError("请先调用 index() 建立索引")

        text_emb = self._get_text_embedding(query)
        scores = (text_emb @ self.audio_embeddings.T).squeeze(0)

        top_k = min(top_k, len(self.audio_paths))
        top_indices = scores.argsort(descending=True)[:top_k]

        return [
            {
                "rank": i + 1,
                "file": os.path.basename(self.audio_paths[idx]),
                "path": self.audio_paths[idx],
                "score": round(scores[idx].item(), 3)
            }
            for i, idx in enumerate(top_indices)
        ]

    def save_index(self, save_path: str):
        """保存索引到文件，下次不用重新计算"""
        torch.save({
            "paths": self.audio_paths,
            "embeddings": self.audio_embeddings
        }, save_path)
        print(f"索引已保存到 {save_path}")

    def load_index(self, save_path: str):
        """加载已有索引"""
        data = torch.load(save_path, weights_only=True)
        self.audio_paths = data["paths"]
        self.audio_embeddings = data["embeddings"]
        print(f"索引加载完成，共 {len(self.audio_paths)} 个文件")


if __name__ == "__main__":
    engine = AudioSearchEngine()

    # 把你的音频目录改成实际路径
    engine.index(r"E:\sound\meeting")
    engine.save_index("audio_index.pt")

    # 测试搜索
    queries = ["人说话的声音", "音乐", "自然环境声"]
    for q in queries:
        print(f"\n查询：'{q}'")
        for r in engine.search(q, top_k=3):
            print(f"  {r['rank']}. {r['file']}  ({r['score']})")