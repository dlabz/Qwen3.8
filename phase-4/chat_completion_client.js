(function(root) {
  function getCompletionUrl(baseUrl) {
    let url;
    try {
      url = new URL(baseUrl);
    } catch (_error) {
      throw new Error('Unesite validan HTTP(S) URL inference servera.');
    }

    if (url.protocol !== 'http:' && url.protocol !== 'https:') {
      throw new Error('Inference server mora koristiti HTTP ili HTTPS.');
    }

    url.pathname = url.pathname.replace(/\/+$/, '');
    if (!url.pathname.endsWith('/chat/completions')) {
      url.pathname += '/chat/completions';
    }
    return url.toString();
  }

  function getText(content) {
    if (typeof content === 'string') return content;
    if (!Array.isArray(content)) return '';
    return content.map(function(part) {
      return part && typeof part.text === 'string' ? part.text : '';
    }).join('');
  }

  async function streamChatCompletion(options) {
    const model = String(options.model || '').trim();
    if (!model) throw new Error('Unesite naziv modela na inference serveru.');

    const headers = { 'Content-Type': 'application/json' };
    if (options.apiKey) {
      headers.Authorization = `Bearer ${options.apiKey}`;
    }

    const requestBody = {
      model: model,
      messages: options.messages,
      temperature: options.temperature,
      top_p: options.topP,
      stream: true
    };
    if (Number.isFinite(options.presencePenalty)) {
      requestBody.presence_penalty = options.presencePenalty;
    }
    if (options.reasoningEffort) {
      requestBody.reasoning_effort = options.reasoningEffort;
    }

    const response = await fetch(getCompletionUrl(options.baseUrl), {
      method: 'POST',
      headers: headers,
      signal: options.signal,
      body: JSON.stringify(requestBody)
    });

    if (!response.ok) {
      const detail = (await response.text()).trim().slice(0, 500);
      throw new Error(`Inference server je vratio HTTP ${response.status}${detail ? `: ${detail}` : '.'}`);
    }

    if (!response.headers.get('content-type')?.includes('text/event-stream')) {
      const payload = await response.json();
      const choice = Array.isArray(payload.choices) ? payload.choices[0] : null;
      const message = choice && choice.message;
      const text = message ? getText(message.content) : '';
      if (!text) throw new Error('Inference server je završio bez teksta odgovora.');
      if (typeof options.onReasoning === 'function') {
        const reasoning = message.reasoning_content || message.reasoning;
        if (typeof reasoning === 'string') options.onReasoning(reasoning);
      }
      if (typeof options.onDelta === 'function') options.onDelta(text);
      return {
        model: typeof payload.model === 'string' ? payload.model : model,
        usage: payload.usage || null
      };
    }

    if (!response.body || typeof response.body.getReader !== 'function') {
      throw new Error('Inference server ne podržava streaming odgovor.');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let contentLength = 0;
    let modelName = model;
    let usage = null;
    let isDone = false;

    function processEvent(data) {
      if (!data || data === '[DONE]') {
        if (data === '[DONE]') isDone = true;
        return;
      }

      let payload;
      try {
        payload = JSON.parse(data);
      } catch (_error) {
        throw new Error('Inference server je poslao neispravan streaming JSON.');
      }

      if (payload.error) {
        const message = typeof payload.error === 'string'
          ? payload.error
          : payload.error.message;
        throw new Error(message || 'Inference server je vratio grešku.');
      }

      if (typeof payload.model === 'string') modelName = payload.model;
      if (payload.usage) usage = payload.usage;

      const choice = Array.isArray(payload.choices) ? payload.choices[0] : null;
      const delta = choice && choice.delta;
      if (!delta) return;

      const reasoning = delta.reasoning_content || delta.reasoning;
      if (typeof reasoning === 'string' && reasoning) {
        if (typeof options.onReasoning === 'function') options.onReasoning(reasoning);
      }

      const text = getText(delta.content);
      if (text) {
        contentLength += text.length;
        if (typeof options.onDelta === 'function') options.onDelta(text);
      }
    }

    function consumeLines(finalChunk) {
      if (finalChunk) buffer += decoder.decode();
      const lines = buffer.split(/\r?\n/);
      buffer = finalChunk ? '' : lines.pop();

      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (line.indexOf('data:') === 0) {
          processEvent(line.slice(5).trimStart());
        }
      }
    }

    try {
      while (!isDone) {
        const result = await reader.read();
        if (result.done) {
          consumeLines(true);
          break;
        }
        buffer += decoder.decode(result.value, { stream: true });
        consumeLines(false);
      }
    } finally {
      reader.releaseLock();
    }

    if (contentLength === 0) {
      throw new Error('Inference server je završio bez teksta odgovora.');
    }

    return { model: modelName, usage: usage };
  }

  const client = { streamChatCompletion: streamChatCompletion };
  root.SwanChatCompletionClient = client;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = client;
  }
})(typeof globalThis !== 'undefined' ? globalThis : window);
