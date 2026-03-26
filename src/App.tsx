import { useEffect, useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import { HiArrowRight } from 'react-icons/hi'
import { AiOutlineLoading3Quarters } from 'react-icons/ai'

type ChatRole = 'system' | 'user' | 'assistant'
type Provider = 'ollama' | 'external'
type ProcessingMode = 'fast' | 'thinking'
type ColorTheme = 'terracotta' | 'blue' | 'green' | 'red'

type ChatMessage = {
  id: string
  role: ChatRole
  content: string
  thinking?: string
}

type ModelReply = {
  content: string
  thinking?: string
}

type AppSettings = {
  provider: Provider
  processingMode: ProcessingMode
  ollamaBaseUrl: string
  ollamaModel: string
  externalBaseUrl: string
  externalApiKey: string
  externalModel: string
  systemPrompt: string
}

const initialMessages: ChatMessage[] = [
  {
    id: crypto.randomUUID(),
    role: 'assistant',
    content:
      'Hi! I can chat through your local Ollama model or an external API. Pick your provider on the left and ask anything.',
  },
]

const initialSettings: AppSettings = {
  provider: 'ollama',
  processingMode: 'fast',
  ollamaBaseUrl: 'http://localhost:11434',
  ollamaModel: '',
  externalBaseUrl: 'https://api.openai.com/v1',
  externalApiKey: '',
  externalModel: 'gpt-4.1-mini',
  systemPrompt: 'You are a helpful AI assistant.',
}

function normalizeBaseUrl(url: string) {
  return url.trim().replace(/\/+$/, '')
}

function extractThinking(content: string): ModelReply {
  const thinkMatch = content.match(/<think>([\s\S]*?)<\/think>/i)

  if (!thinkMatch) {
    return { content }
  }

  const thinking = thinkMatch[1]?.trim()
  const cleanedContent = content.replace(/<think>[\s\S]*?<\/think>/gi, '').trim()

  return {
    content: cleanedContent,
    thinking: thinking || undefined,
  }
}

async function sendToOllama(
  baseUrl: string,
  model: string,
  messages: ChatMessage[],
  processingMode: ProcessingMode,
): Promise<ModelReply> {
  const response = await fetch(`${normalizeBaseUrl(baseUrl)}/api/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      stream: false,
      think: processingMode === 'thinking',
      messages: messages.map((message) => ({
        role: message.role,
        content: message.content,
      })),
    }),
  })

  if (!response.ok) {
    const details = await response.text()
    throw new Error(`Ollama request failed (${response.status}): ${details}`)
  }

  const data = await response.json()
  const messageContent = data?.message?.content ?? ''
  const parsed = extractThinking(messageContent)
  const explicitThinking =
    typeof data?.message?.thinking === 'string'
      ? data.message.thinking.trim()
      : ''

  return {
    content: parsed.content || messageContent,
    thinking: explicitThinking || parsed.thinking,
  }
}

async function sendToExternalApi(
  baseUrl: string,
  apiKey: string,
  model: string,
  messages: ChatMessage[],
  processingMode: ProcessingMode,
): Promise<ModelReply> {
  const endpoint = `${normalizeBaseUrl(baseUrl)}/chat/completions`
  const headers = {
    'Content-Type': 'application/json',
    Authorization: `Bearer ${apiKey.trim()}`,
  }

  const payloadWithReasoning = {
    model,
    messages: messages.map((message) => ({
      role: message.role,
      content: message.content,
    })),
    reasoning_effort: processingMode === 'thinking' ? 'high' : 'low',
  }

  let response = await fetch(endpoint, {
    method: 'POST',
    headers,
    body: JSON.stringify(payloadWithReasoning),
  })

  if (!response.ok && response.status >= 400 && response.status < 500) {
    const errorText = await response.text()
    const looksLikeUnsupportedReasoningField =
      /reasoning_effort|unknown|unrecognized|additional properties|invalid/i.test(
        errorText,
      )

    if (looksLikeUnsupportedReasoningField) {
      response = await fetch(endpoint, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          model,
          messages: messages.map((message) => ({
            role: message.role,
            content: message.content,
          })),
        }),
      })
    } else {
      throw new Error(`External API request failed (${response.status}): ${errorText}`)
    }
  }

  if (!response.ok) {
    const details = await response.text()
    throw new Error(`External API request failed (${response.status}): ${details}`)
  }

  const data = await response.json()
  const choiceMessage = data?.choices?.[0]?.message
  const messageContent = choiceMessage?.content ?? ''
  const parsed = extractThinking(messageContent)
  const externalThinking =
    (typeof choiceMessage?.reasoning_content === 'string'
      ? choiceMessage.reasoning_content
      : '') ||
    (typeof choiceMessage?.reasoning === 'string' ? choiceMessage.reasoning : '')

  return {
    content: parsed.content || messageContent,
    thinking: externalThinking.trim() || parsed.thinking,
  }
}

async function stopOllamaModel(baseUrl: string, model: string): Promise<void> {
  const response = await fetch(`${normalizeBaseUrl(baseUrl)}/api/generate`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      prompt: '',
      stream: false,
      keep_alive: 0,
    }),
  })

  if (!response.ok) {
    const details = await response.text()
    throw new Error(`Failed to stop model (${response.status}): ${details}`)
  }
}

function App() {
  const [settings, setSettings] = useState<AppSettings>(initialSettings)
  const [messages, setMessages] = useState<ChatMessage[]>(initialMessages)
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState('')
  const [showThinking, setShowThinking] = useState(false)
  const [ollamaModels, setOllamaModels] = useState<string[]>([])
  const [isLoadingOllamaModels, setIsLoadingOllamaModels] = useState(false)
  const [ollamaModelsError, setOllamaModelsError] = useState('')
  const [isStoppingModel, setIsStoppingModel] = useState(false)
  const [theme, setTheme] = useState<ColorTheme>('terracotta')

  useEffect(() => {
    if (theme === 'terracotta') {
      document.documentElement.removeAttribute('data-theme')
    } else {
      document.documentElement.setAttribute('data-theme', theme)
    }
  }, [theme])

  const providerSummary = useMemo(() => {
    const modeLabel = settings.processingMode === 'thinking' ? 'Thinking' : 'Fast'

    if (settings.provider === 'ollama') {
      return `Using Ollama • ${settings.ollamaModel} • ${modeLabel}`
    }

    return `Using External API • ${settings.externalModel} • ${modeLabel}`
  }, [
    settings.externalModel,
    settings.ollamaModel,
    settings.processingMode,
    settings.provider,
  ])

  const canSend = input.trim().length > 0 && !isLoading

  const availableOllamaModels = useMemo(() => {
    if (!settings.ollamaModel.trim()) {
      return ollamaModels
    }

    if (ollamaModels.includes(settings.ollamaModel)) {
      return ollamaModels
    }

    return [settings.ollamaModel, ...ollamaModels]
  }, [ollamaModels, settings.ollamaModel])

  async function loadOllamaModels() {
    setOllamaModelsError('')
    setIsLoadingOllamaModels(true)

    try {
      const response = await fetch(
        `${normalizeBaseUrl(settings.ollamaBaseUrl)}/api/tags`,
      )

      if (!response.ok) {
        const details = await response.text()
        throw new Error(`Failed to load models (${response.status}): ${details}`)
      }

      const data = await response.json()
      const modelNames = Array.isArray(data?.models)
        ? data.models
          .map((model: { name?: string }) => model.name?.trim() ?? '')
          .filter((name: string) => Boolean(name))
        : []

      setOllamaModels(modelNames)
    } catch (requestError) {
      setOllamaModelsError(
        requestError instanceof Error
          ? requestError.message
          : 'Could not fetch Ollama models.',
      )
    } finally {
      setIsLoadingOllamaModels(false)
    }
  }

  useEffect(() => {
    if (settings.provider !== 'ollama') {
      return
    }

    void loadOllamaModels()
  }, [settings.ollamaBaseUrl, settings.provider])

  async function handleStopSelectedModel() {
    const modelName = settings.ollamaModel.trim()

    if (!modelName) {
      setError('Select or enter an Ollama model to stop.')
      return
    }

    setError('')
    setIsStoppingModel(true)

    try {
      await stopOllamaModel(settings.ollamaBaseUrl, modelName)
    } catch (stopError) {
      setError(
        stopError instanceof Error
          ? stopError.message
          : 'Failed to stop selected Ollama model.',
      )
    } finally {
      setIsStoppingModel(false)
    }
  }

  async function handleSend(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const prompt = input.trim()
    if (!prompt || isLoading) {
      return
    }

    if (settings.provider === 'external' && !settings.externalApiKey.trim()) {
      setError('Set your external API key before sending a message.')
      return
    }

    setError('')
    setInput('')

    const newUserMessage: ChatMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: prompt,
    }

    const messageContext: ChatMessage[] = [
      ...(settings.systemPrompt.trim()
        ? [
          {
            id: 'system-message',
            role: 'system' as const,
            content: settings.systemPrompt.trim(),
          },
        ]
        : []),
      ...messages,
      newUserMessage,
    ]

    setMessages((current) => [...current, newUserMessage])
    setIsLoading(true)

    try {
      const reply =
        settings.provider === 'ollama'
          ? await sendToOllama(
            settings.ollamaBaseUrl,
            settings.ollamaModel,
            messageContext,
            settings.processingMode,
          )
          : await sendToExternalApi(
            settings.externalBaseUrl,
            settings.externalApiKey,
            settings.externalModel,
            messageContext,
            settings.processingMode,
          )

      const assistantMessage: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: reply.content || 'No response content returned by the model.',
        thinking: reply.thinking,
      }

      setMessages((current) => [...current, assistantMessage])
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : 'Request failed. Check your settings and try again.',
      )
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <main className="app-shell">
      <aside className="control-panel">
        <h1>AI Chat</h1>
        <p className="subtitle">Local And API Based LLM Chat</p>

        <div className="theme-picker">
          <span>Theme</span>
          {(['terracotta', 'blue', 'green', 'red'] as ColorTheme[]).map((t) => (
            <button
              key={t}
              type="button"
              className={`theme-dot${theme === t ? ' active' : ''}`}
              data-color={t}
              onClick={() => setTheme(t)}
              aria-label={`${t} theme`}
            />
          ))}
        </div>

        <label className="field">
          <span>Provider</span>
          <select
            value={settings.provider}
            onChange={(event) =>
              setSettings((current) => ({
                ...current,
                provider: event.target.value as Provider,
              }))
            }
          >
            <option value="ollama">Local (Ollama)</option>
            <option value="external">External API</option>
          </select>
        </label>

        <label className="field">
          <span>Model Processing</span>
          <div className="inline-controls mode-toggle">
            <button
              type="button"
              className={
                settings.processingMode === 'fast' ? 'mode-btn active' : 'mode-btn'
              }
              onClick={() =>
                setSettings((current) => ({
                  ...current,
                  processingMode: 'fast',
                }))
              }
            >
              Fast
            </button>
            <button
              type="button"
              className={
                settings.processingMode === 'thinking' ? 'mode-btn active' : 'mode-btn'
              }
              onClick={() =>
                setSettings((current) => ({
                  ...current,
                  processingMode: 'thinking',
                }))
              }
            >
              Thinking
            </button>
          </div>
        </label>

        {settings.provider === 'ollama' ? (
          <>
            <label className="field">
              <span>Ollama Base URL</span>
              <input
                value={settings.ollamaBaseUrl}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    ollamaBaseUrl: event.target.value,
                  }))
                }
                placeholder="http://localhost:11434"
              />
            </label>
            <label className="field">
              <span>Ollama Model</span>
              <div className="inline-controls model-controls">
                <select
                  value={settings.ollamaModel}
                  onChange={(event) =>
                    setSettings((current) => ({
                      ...current,
                      ollamaModel: event.target.value,
                    }))
                  }
                >
                  {availableOllamaModels.length === 0 ? (
                    <option value={settings.ollamaModel || ''}>
                      No installed model found
                    </option>
                  ) : null}
                  {availableOllamaModels.map((modelName) => (
                    <option key={modelName} value={modelName}>
                      {modelName}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() => {
                    void loadOllamaModels()
                  }}
                  disabled={isLoadingOllamaModels}
                >
                  {isLoadingOllamaModels ? 'Loading…' : 'Refresh'}
                </button>
                <button
                  type="button"
                  className="ghost-btn"
                  onClick={() => {
                    void handleStopSelectedModel()
                  }}
                  disabled={isStoppingModel || !settings.ollamaModel.trim()}
                >
                  {isStoppingModel ? 'Stopping…' : 'Stop model'}
                </button>
              </div>
              <input
                value={settings.ollamaModel}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    ollamaModel: event.target.value,
                  }))
                }
                placeholder="Or type custom model"
              />
            </label>
            {ollamaModelsError ? (
              <p className="error-text inline-error">{ollamaModelsError}</p>
            ) : null}
          </>
        ) : (
          <>
            <label className="field">
              <span>API Base URL</span>
              <input
                value={settings.externalBaseUrl}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    externalBaseUrl: event.target.value,
                  }))
                }
                placeholder="https://api.openai.com/v1"
              />
            </label>
            <label className="field">
              <span>API Key</span>
              <input
                type="password"
                value={settings.externalApiKey}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    externalApiKey: event.target.value,
                  }))
                }
                placeholder="sk-..."
              />
            </label>
            <label className="field">
              <span>External Model</span>
              <input
                value={settings.externalModel}
                onChange={(event) =>
                  setSettings((current) => ({
                    ...current,
                    externalModel: event.target.value,
                  }))
                }
                placeholder="gpt-4.1-mini"
              />
            </label>
          </>
        )}

        <label className="field">
          <span>System Prompt</span>
          <textarea
            rows={4}
            value={settings.systemPrompt}
            onChange={(event) =>
              setSettings((current) => ({
                ...current,
                systemPrompt: event.target.value,
              }))
            }
          />
        </label>
      </aside>

      <section className="chat-panel">
        <header className="chat-header">
          <div>
            <strong>{providerSummary}</strong>
          </div>
          <div className="header-actions">
            <label className="thinking-toggle">
              <input
                type="checkbox"
                checked={showThinking}
                onChange={(event) => setShowThinking(event.target.checked)}
              />
              <span>Show thinking</span>
            </label>
            <button
              className="ghost-btn"
              onClick={() => {
                setMessages(initialMessages)
                setError('')
              }}
              type="button"
            >
              New chat
            </button>
          </div>
        </header>

        <div className="messages" role="log" aria-live="polite">
          {messages.map((message) => (
            <article key={message.id} className={`message message-${message.role}`}>
              <h2>{message.role === 'assistant' ? 'Assistant' : 'You'}</h2>
              <p>{message.content}</p>
              {message.role === 'assistant' && message.thinking && showThinking ? (
                <section className="thinking-box">
                  <h3>Thinking</h3>
                  <p>{message.thinking}</p>
                </section>
              ) : null}
            </article>
          ))}
          {isLoading ? (
            <article className="message message-assistant">
              <h2>Assistant</h2>
              <p>Thinking…</p>
            </article>
          ) : null}
        </div>

        <form className="composer" onSubmit={handleSend}>
          <textarea
            rows={3}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                if (canSend) {
                  handleSend(event as unknown as FormEvent<HTMLFormElement>)
                }
              }
            }}
            placeholder="Message the assistant"
          />
          <button type="submit" disabled={!canSend}>
            {isLoading ? <AiOutlineLoading3Quarters className="spin-icon" /> : <HiArrowRight />}
            {isLoading ? 'Sending…' : 'Send'}
          </button>
        </form>

        {error ? <p className="error-text">{error}</p> : null}
      </section>
    </main>
  )
}

export default App
