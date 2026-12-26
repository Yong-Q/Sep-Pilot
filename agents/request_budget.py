"""Bound model requests without deleting conversation or evidence."""
import json

MAX_REQUEST_CHARACTERS=300_000

def project_attachments(messages, *, for_cli=False):
    """Count PNG bytes separately from prompt text and preserve the original request."""
    import base64
    projected = []
    images = []
    total = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            projected.append(message)
            continue
        blocks = []
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "image":
                blocks.append(block)
                continue
            source = block.get("source")
            if (not isinstance(source, dict) or source.get("type") != "base64"
                    or source.get("media_type") != "image/png" or not isinstance(source.get("data"), str)):
                if for_cli:
                    raise ValueError("Expected a bounded base64 PNG image")
                blocks.append(block)
                continue
            if len(source["data"]) > 2_796_204 or len(images) >= 8:
                raise ValueError("PNG attachment exceeds the image budget")
            try:
                data = base64.b64decode(source["data"], validate=True)
            except ValueError:
                raise ValueError("Invalid PNG attachment encoding") from None
            total += len(data)
            if not data.startswith(bytes.fromhex("89504e470d0a1a0a")) or len(data) > 2 * 1024**2 or total > 8 * 1024**2:
                raise ValueError("Invalid or oversized PNG attachment")
            images.append(data)
            marker = f"[Attached PNG image {len(images)}]"
            if for_cli:
                blocks.append({"type": "text", "text": marker})
            else:
                blocks.append({**block, "source": {**source, "data": marker}})
        projected.append({**message, "content": blocks})
    return projected, images


def ensure_request_budget(kwargs,limit=MAX_REQUEST_CHARACTERS):
    if isinstance(kwargs.get("messages"), list):
        messages, _ = project_attachments(kwargs["messages"])
        kwargs = {**kwargs, "messages": messages}
    count=len(json.dumps(kwargs,ensure_ascii=False,default=str,separators=(',',':')))
    if count>limit:
        # Counts only: never expose user content, tool arguments or credentials.
        sizes={key:len(json.dumps(kwargs.get(key),ensure_ascii=False,default=str,separators=(',',':')))
               for key in ('system','messages','tools')}
        rows=kwargs.get('messages') if isinstance(kwargs.get('messages'),list) else []
        largest=max((len(json.dumps(item,ensure_ascii=False,default=str,separators=(',',':'))) for item in rows),default=0)
        raise ValueError('上下文仍超出安全请求预算，未发送模型请求；原始对话、审批状态和证据均已保留。'
                         '请缩小本次请求范围或检查过大的工具结果。'
                         f'（请求字符数={count}，上限={limit}，系统={sizes["system"]}，消息={sizes["messages"]}，工具={sizes["tools"]}，最大单条消息={largest}）')
    return count
