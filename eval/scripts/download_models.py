from modelscope.hub.snapshot_download import snapshot_download
snapshot_download(
    #模型下载
    model_id="deepseek-ai/DeepSeek-V2-Lite-Chat",
    local_dir="/mnt/workspace/AIprojects/models/Deepseek-ai/deepseek-v2-lite-chat"
)
