const test = require('node:test');
const assert = require('node:assert/strict');
const { streamChatCompletion } = require('./chat_completion_client.js');

test('streams content and reasoning from an OpenAI-compatible response', async (t) => {
  const originalFetch = global.fetch;
  t.after(() => {
    global.fetch = originalFetch;
  });

  let requestUrl;
  let requestOptions;
  global.fetch = async (url, options) => {
    requestUrl = url;
    requestOptions = options;
    return new Response([
      'data: {"model":"qwen-test","choices":[{"delta":{"reasoning_content":"Check. "}}]}',
      '',
      'data: {"choices":[{"delta":{"content":"Hello"}}]}',
      '',
      'data: {"choices":[{"delta":{"content":" world"}}]}',
      '',
      'data: [DONE]',
      ''
    ].join('\n'), {
      headers: { 'Content-Type': 'text/event-stream' }
    });
  };

  const content = [];
  const reasoning = [];
  const result = await streamChatCompletion({
    baseUrl: 'http://localhost:11434/v1/',
    model: 'qwen-test',
    apiKey: 'secret',
    messages: [{ role: 'user', content: 'hello' }],
    temperature: 0.7,
    topP: 0.8,
    onDelta: (text) => content.push(text),
    onReasoning: (text) => reasoning.push(text)
  });

  assert.equal(requestUrl, 'http://localhost:11434/v1/chat/completions');
  assert.equal(requestOptions.headers.Authorization, 'Bearer secret');
  assert.deepEqual(JSON.parse(requestOptions.body).messages, [{ role: 'user', content: 'hello' }]);
  assert.equal(content.join(''), 'Hello world');
  assert.equal(reasoning.join(''), 'Check. ');
  assert.equal(result.model, 'qwen-test');
});

test('reports server errors instead of fabricating a response', async (t) => {
  const originalFetch = global.fetch;
  t.after(() => {
    global.fetch = originalFetch;
  });
  global.fetch = async () => new Response('model unavailable', { status: 503 });

  await assert.rejects(
    streamChatCompletion({
      baseUrl: 'http://localhost:11434/v1',
      model: 'qwen-test',
      messages: [{ role: 'user', content: 'hello' }]
    }),
    /HTTP 503: model unavailable/
  );
});
