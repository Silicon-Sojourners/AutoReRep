import { computed, nextTick, ref, watch, type Ref } from 'vue'
import { api, errorText, type Protocol, type Provider, type SavedModel, type Settings } from '../api'
import { t, ui } from '../i18n'
import { provider } from '../lab/research'

export const FALLBACK_URLS: Record<Protocol, string> = {
  openai_chat: 'https://api.openai.com/v1',
  openai_responses: 'https://api.openai.com/v1',
  anthropic_messages: 'https://api.anthropic.com',
  google_gemini: 'https://generativelanguage.googleapis.com',
}

export function inferInitialProvider(value: string): Provider {
  const clean = value.trim().toLowerCase()
  if (clean.startsWith('deepseek')) return 'deepseek'
  if (clean.startsWith('gpt-') || clean.startsWith('o1') || clean.startsWith('o3') || clean.startsWith('o4')) {
    return 'openai'
  }
  return 'custom'
}

export function endpointScope(url: string) {
  const raw = url.trim()
  try {
    const parsed = new URL(raw)
    const scheme = parsed.protocol.replace(/:$/, '').toLowerCase()
    const hostname = parsed.hostname.toLowerCase()
    const port =
      parsed.port || (scheme === 'https' ? '443' : scheme === 'http' ? '80' : '')
    const host = hostname.includes(':') && !hostname.startsWith('[') ? `[${hostname}]` : hostname
    const origin = port ? `${scheme}://${host}:${port}` : `${scheme}://${host}`
    const path = parsed.pathname.replace(/\/+/g, '/').replace(/\/+$/, '')
    return `${origin}${path}`
  } catch {
    return raw.toLowerCase().replace(/\/+$/, '')
  }
}

export function useModelSettings(settings: Settings, apiClient: Pick<typeof api, 'fetchModels' | 'checkSettings'> = api) {
  const protocolDefaults = computed<Record<Protocol, string>>(() => ({
    ...FALLBACK_URLS,
    ...(settings.protocol_defaults || {}),
  }))

  const presetInfo = computed(() => ({
    deepseek: settings.presets?.deepseek || {
      provider: 'deepseek' as Provider,
      protocol: 'openai_chat' as Protocol,
      base_url: 'https://api.deepseek.com',
      default_model: 'deepseek-flash',
      models: ['deepseek-flash', 'deepseek-v4-pro'],
    },
    openai: settings.presets?.openai || {
      provider: 'openai' as Provider,
      protocol: 'openai_responses' as Protocol,
      base_url: 'https://api.openai.com/v1',
      default_model: 'gpt-6.3-astra',
      models: ['gpt-6.3-astra', 'gpt-6.2-sol', 'gpt-6.2-terra', 'gpt-6-luna', 'gpt-5.6-luna'],
    },
  }))

  const initialProvider: Provider = settings.provider || inferInitialProvider(settings.model)
  const providerId = ref<Provider>(initialProvider)
  const protocol = ref<Protocol>(
    settings.protocol ||
      (initialProvider === 'custom' ? 'openai_chat' : presetInfo.value[initialProvider].protocol),
  )
  const baseUrl = ref(
    settings.base_url ||
      (initialProvider === 'custom'
        ? protocolDefaults.value[protocol.value]
        : presetInfo.value[initialProvider].base_url),
  )
  const noAuth = ref(Boolean(settings.no_auth && initialProvider === 'custom'))
  const model = ref(settings.model)
  const apiKey = ref('')
  const checking = ref(false)
  const fetchingModels = ref(false)
  const fetchedModels = ref<string[]>([])
  const savedModels = ref<SavedModel[]>([...(settings.saved_models || [])])
  const savedDirty = ref(false)
  const checkResult: Ref<{ ok: boolean; message: string } | undefined> = ref()
  const issue = ref('')

  const presetModelOptions = computed(() => {
    if (providerId.value === 'deepseek') {
      return (presetInfo.value.deepseek.models || [presetInfo.value.deepseek.default_model]).map((id) => ({
        label: `DeepSeek · ${id}`,
        value: id,
      }))
    }
    if (providerId.value === 'openai') {
      return (presetInfo.value.openai.models || [presetInfo.value.openai.default_model]).map((id) => ({
        label: `OpenAI · ${id}`,
        value: id,
      }))
    }
    return []
  })

  const modelOptions = computed(() => {
    if (fetchedModels.value.length) {
      return fetchedModels.value.map((id) => ({ label: id, value: id }))
    }
    return presetModelOptions.value
  })

  const modelPlaceholder = computed(() =>
    providerId.value === 'custom'
      ? t('输入模型 ID，或点击右侧获取模型列表', 'Enter model ID or fetch model list', 'Saisir ou récupérer un modèle')
      : presetModelOptions.value[0]?.value || 'deepseek-flash',
  )

  const family = computed(() => provider(model.value, providerId.value, protocol.value))
  const urlPlaceholder = computed(() =>
    providerId.value === 'custom'
      ? protocolDefaults.value[protocol.value]
      : presetInfo.value[providerId.value].base_url,
  )
  const effectiveUrl = computed(() => (baseUrl.value.trim() || urlPlaceholder.value).replace(/\/+$/, ''))
  const keySlot = computed(() => `${providerId.value}|${endpointScope(effectiveUrl.value)}`)
  const savedSlot = computed(() => {
    const p = settings.provider || inferInitialProvider(settings.model)
    const pr = settings.protocol || (p === 'custom' ? 'openai_chat' : presetInfo.value[p].protocol)
    const url = settings.base_url || (p === 'custom' ? protocolDefaults.value[pr] : presetInfo.value[p].base_url)
    return `${p}|${endpointScope(url)}`
  })
  const knownKey = computed(
    () => Boolean(noAuth.value && providerId.value === 'custom') || (settings.connected && keySlot.value === savedSlot.value),
  )

  function entryKey(item: Pick<SavedModel, 'provider' | 'protocol' | 'base_url' | 'model' | 'no_auth'>) {
    return [
      item.provider,
      item.protocol,
      item.base_url.trim().replace(/\/+$/, ''),
      item.model.trim(),
      item.no_auth ? '1' : '0',
    ].join('|')
  }

  const currentKey = computed(() =>
    entryKey({
      provider: providerId.value,
      protocol: protocol.value,
      base_url: effectiveUrl.value,
      model: model.value,
      no_auth: providerId.value === 'custom' && noAuth.value,
    }),
  )

  function addSavedModel() {
    const id = model.value.trim()
    if (!id) return
    const entry: SavedModel = {
      provider: providerId.value,
      protocol: protocol.value,
      base_url: effectiveUrl.value,
      no_auth: providerId.value === 'custom' && noAuth.value,
      model: id,
    }
    const key = entryKey(entry)
    if (!savedModels.value.some((item) => entryKey(item) === key)) {
      savedModels.value.push(entry)
      savedDirty.value = true
    }
  }

  function applySavedModel(item: SavedModel) {
    fetchedModels.value = []
    providerId.value = item.provider
    protocol.value = item.protocol
    baseUrl.value =
      item.base_url ||
      (item.provider === 'custom'
        ? protocolDefaults.value[item.protocol]
        : presetInfo.value[item.provider].base_url)
    noAuth.value = Boolean(item.no_auth && item.provider === 'custom')
    model.value = item.model
  }

  function removeSavedModel(index: number) {
    savedModels.value.splice(index, 1)
    savedDirty.value = true
  }

  function savedTag(item: SavedModel) {
    if (item.provider === 'deepseek') return 'DS'
    if (item.provider === 'openai') return 'GPT'
    return {
      openai_chat: 'Chat',
      openai_responses: 'Resp',
      anthropic_messages: 'Claude',
      google_gemini: 'Gemini',
    }[item.protocol]
  }

  function onProviderChange(next: Provider) {
    providerId.value = next
    fetchedModels.value = []
    if (next === 'deepseek' || next === 'openai') {
      const preset = presetInfo.value[next]
      protocol.value = preset.protocol
      baseUrl.value = preset.base_url
      noAuth.value = false
      if (!model.value.trim() || inferInitialProvider(model.value) !== next) {
        model.value = preset.default_model
      }
    } else {
      const presetModels = new Set([
        ...(presetInfo.value.deepseek.models || [presetInfo.value.deepseek.default_model]),
        ...(presetInfo.value.openai.models || [presetInfo.value.openai.default_model]),
      ])
      if (
        protocol.value === presetInfo.value.openai.protocol &&
        baseUrl.value === presetInfo.value.openai.base_url
      ) {
        protocol.value = 'openai_chat'
        baseUrl.value = protocolDefaults.value.openai_chat
      } else if (
        !baseUrl.value.trim() ||
        baseUrl.value === presetInfo.value.deepseek.base_url ||
        baseUrl.value === presetInfo.value.openai.base_url
      ) {
        baseUrl.value = protocolDefaults.value[protocol.value]
      }
      if (presetModels.has(model.value)) {
        model.value = ''
      }
    }
  }

  // Only adjust base URL defaults when the user manually changes the protocol selector.
  function onProtocolChange(next: Protocol) {
    const prev = protocol.value
    protocol.value = next
    fetchedModels.value = []
    if (providerId.value !== 'custom') return
    const current = baseUrl.value.trim()
    if (
      !current ||
      current === protocolDefaults.value[prev] ||
      current === presetInfo.value.deepseek.base_url ||
      current === presetInfo.value.openai.base_url
    ) {
      baseUrl.value = protocolDefaults.value[next]
    }
  }

  let fetchSeq = 0
  let checkSeq = 0

  watch([baseUrl, apiKey, noAuth], () => {
    fetchSeq += 1
    fetchingModels.value = false
    fetchedModels.value = []
  })
  watch(keySlot, () => {
    apiKey.value = ''
    issue.value = ''
  })
  watch(noAuth, (enabled) => {
    if (enabled) apiKey.value = ''
  })
  watch([providerId, protocol, baseUrl, noAuth, model, apiKey, () => ui.primary], () => {
    checkSeq += 1
    checking.value = false
    checkResult.value = undefined
    issue.value = ''
  })

  function effectiveNoAuth() {
    return providerId.value === 'custom' && noAuth.value
  }

  function currentSnapshot() {
    return {
      provider: providerId.value,
      protocol: protocol.value,
      base_url: baseUrl.value,
      no_auth: effectiveNoAuth(),
      model: model.value,
      api_key: apiKey.value,
    }
  }

  function sameEndpointAndAuth(s: {
    provider: Provider
    protocol: Protocol
    base_url: string
    no_auth: boolean
    api_key: string
  }) {
    return (
      s.provider === providerId.value &&
      s.protocol === protocol.value &&
      s.base_url === baseUrl.value &&
      s.no_auth === effectiveNoAuth() &&
      s.api_key === apiKey.value
    )
  }

  function sameSnapshot(s: ReturnType<typeof currentSnapshot>) {
    return sameEndpointAndAuth(s) && s.model === model.value
  }

  async function loadModels() {
    const seq = ++fetchSeq
    const snapshot = currentSnapshot()
    fetchingModels.value = true
    checkResult.value = undefined
    try {
      const result = await apiClient.fetchModels(snapshot)
      if (seq === fetchSeq && sameEndpointAndAuth(snapshot)) {
        if (result.ok) {
          fetchedModels.value = result.models
          if (!model.value.trim() && result.models.length) {
            model.value = result.models[0]
            await nextTick()
          }
        }
        if (seq === fetchSeq && sameEndpointAndAuth(snapshot)) {
          checkResult.value = { ok: result.ok, message: result.message }
        }
      }
    } catch (e) {
      if (seq === fetchSeq && sameEndpointAndAuth(snapshot)) {
        checkResult.value = { ok: false, message: errorText(e) }
      }
    } finally {
      if (seq === fetchSeq) {
        fetchingModels.value = false
      }
    }
  }

  async function checkConnection() {
    const seq = ++checkSeq
    const snapshot = currentSnapshot()
    checking.value = true
    checkResult.value = undefined
    try {
      const result = await apiClient.checkSettings(snapshot)
      if (seq === checkSeq && sameSnapshot(snapshot)) {
        checkResult.value = result
      }
    } catch (e) {
      if (seq === checkSeq && sameSnapshot(snapshot)) {
        checkResult.value = { ok: false, message: errorText(e) }
      }
    } finally {
      if (seq === checkSeq) {
        checking.value = false
      }
    }
  }

  return {
    providerId,
    protocol,
    baseUrl,
    noAuth,
    model,
    apiKey,
    checking,
    fetchingModels,
    fetchedModels,
    savedModels,
    savedDirty,
    checkResult,
    issue,
    presetInfo,
    protocolDefaults,
    presetModelOptions,
    modelOptions,
    modelPlaceholder,
    family,
    urlPlaceholder,
    effectiveUrl,
    keySlot,
    savedSlot,
    knownKey,
    currentKey,
    entryKey,
    addSavedModel,
    applySavedModel,
    removeSavedModel,
    savedTag,
    onProviderChange,
    onProtocolChange,
    loadModels,
    checkConnection,
  }
}
