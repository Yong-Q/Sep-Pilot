"""Identify a provider-declared malformed model tool proposal before dispatch."""
import anthropic

class MalformedProviderToolJSON(Exception):
    """The provider rejected its generated tool JSON; no tool was returned."""

def malformed_tool_json(error):
    if not isinstance(error,anthropic.BadRequestError) or getattr(error,'status_code',None)!=400:return False
    body=getattr(error,'body',None)
    if not isinstance(body,dict):return False
    nested=body.get('error')
    message=nested.get('message') if isinstance(nested,dict) else body.get('message')
    return isinstance(message,str) and message.startswith('Unable to parse tool parameter JSON from model.')


def guarded_stream_events(stream):
    """Normalize the Anthropic SDK's local incremental JSON parser failure.

    Restrict matching to iteration, before dispatch. Do not retain the SDK
    exception or include its serialized model proposal in user-facing errors.
    """
    try:
        yield from stream
    except ValueError as error:
        if not (isinstance(error.__cause__, ValueError) and
                str(error).startswith('Unable to parse tool parameter JSON from model.') and
                '. JSON: ' in str(error)):
            raise
    else:
        return
    raise MalformedProviderToolJSON('流式工具参数解析失败，本次提案未执行。')
