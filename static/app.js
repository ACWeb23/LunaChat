let state = {
  user: null,
  activeSettingsTab: 'profile',
  chats: [],
  activeChatId: null,
  messages: [],
  editingMessageIndex: null,
  attachedFile: null,
  workflows: [],
  mcp: {
    internal: {
      enabled: true,
      enable_image_generation: true,
      enable_web_search: true,
      enable_math: true,
      search_provider: 'duckduckgo',
      safe_search: 'moderate',
      custom_search_url: '',
      tools: []
    },
    external_servers: []
  },
  slideIndices: {},
  pendingTasks: {},
  viewer: {
    messageIndex: null,
    slideIndex: 0,
    images: [],
    prompt: ''
  }
};

function getPendingTaskState(chatId) {
  if (!chatId) return { llm: false, image: false };
  if (!state.pendingTasks[chatId]) {
    state.pendingTasks[chatId] = { llm: false, image: false };
  }
  return state.pendingTasks[chatId];
}

function updateComposerPendingUI() {
  const task = getPendingTaskState(state.activeChatId);
  const sendBtn = document.getElementById('sendBtn');
  if (sendBtn) {
    sendBtn.disabled = Boolean(task.llm);
    sendBtn.textContent = task.llm ? 'Thinking...' : 'Send';
  }

  const imageButton = document.getElementById('btnGenContext');
  imageButton.disabled = Boolean(task.image);
  imageButton.classList.toggle('busy', Boolean(task.image));
  document.getElementById('genBtnMainLabel').textContent = task.image ? 'Generating...' : 'Illustrate chat';
}

async function apiFetch(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let errText = await res.text();
    try {
      const j = JSON.parse(errText);
      errText = j.detail || errText;
    } catch (_) {}
    throw new Error(errText);
  }
  return res.json();
}

async function initApp() {
  await Promise.all([
    loadUser(),
    loadChats(),
    loadAdaptersAndThinking(),
    loadConfigAndStatus(),
    loadWorkflows(),
    loadMcpServers(),
  ]);
  await openLatestChat();
}

/* =========================================================
   USER PROFILE
   ========================================================= */
async function loadUser() {
  state.user = await apiFetch('/api/user');
  const displayName = state.user.name || 'User';
  const nameEl = document.getElementById('userNameDisplay');
  if (nameEl) nameEl.textContent = displayName;

  const badgeEl = document.getElementById('userInitialBadge');
  if (badgeEl) {
    badgeEl.textContent = displayName.trim().charAt(0).toUpperCase() || 'U';
  }

  const cfgNameEl = document.getElementById('cfgUserName');
  const cfgDescEl = document.getElementById('cfgUserDesc');
  if (cfgNameEl) cfgNameEl.value = displayName;
  if (cfgDescEl) cfgDescEl.value = state.user.profile_description || '';

  if (state.user.example_turn_preview) {
    const previewEl = document.getElementById('turnPreviewBox');
    if (previewEl) previewEl.textContent = state.user.example_turn_preview;
  }
}

/* =========================================================
   MOBILE SIDEBAR DRAWER
   ========================================================= */
function toggleMobileSidebar() {
  document.getElementById('appSidebar').classList.toggle('open');
  document.getElementById('sidebarOverlay').classList.toggle('open');
}

function closeMobileSidebar() {
  document.getElementById('appSidebar').classList.remove('open');
  document.getElementById('sidebarOverlay').classList.remove('open');
}

async function openLatestChat() {
  if (state.chats.length > 0) {
    await loadChatSession(state.chats[0].ChatID);
  } else {
    await startNewChat();
  }
}

async function loadChats() {
  state.chats = await apiFetch('/api/chats');
  renderChatList();
}

function renderChatList() {
  const current = state.chats.find(c => c.ChatID === state.activeChatId);
  document.getElementById('chatTitle').textContent = current?.Title || 'New Chat';
  const container = document.getElementById('chatList');
  container.innerHTML = '';
  state.chats.forEach(c => {
    const task = getPendingTaskState(c.ChatID);
    const isPending = task.llm || task.image;
    const div = document.createElement('div');
    div.className = 'chat-item' + (state.activeChatId === c.ChatID ? ' active' : '');
    div.onclick = () => {
      closeMobileSidebar();
      loadChatSession(c.ChatID);
    };
    div.innerHTML = `
      <span class="chat-item-title">${escapeHtml(c.Title || ('Chat #' + c.ChatID))}${isPending ? ' <span class="badge" style="margin-left:4px;">Working...</span>' : ''}</span>
      <button class="del-btn" title="Delete chat" onclick="deleteChat(event, ${c.ChatID})">&times;</button>
    `;
    container.appendChild(div);
  });
}

async function startNewChat() {
  closeMobileSidebar();
  const created = await apiFetch('/api/chats', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}'
  });
  state.activeChatId = created.ChatID;
  state.messages = created.messages || [];
  state.editingMessageIndex = null;
  await loadChats();
  updateComposerPendingUI();
  renderMessages();
}

async function loadChatSession(chatId) {
  const data = await apiFetch(`/api/chats/${chatId}`);
  state.activeChatId = data.ChatID;
  state.messages = data.messages || [];
  state.editingMessageIndex = null;
  renderChatList();
  updateComposerPendingUI();
  renderMessages();
}

async function deleteChat(e, chatId) {
  e.stopPropagation();
  await apiFetch(`/api/chats/${chatId}`, { method: 'DELETE' });
  await loadChats();
  if (state.activeChatId === chatId) {
    if (state.chats.length > 0) {
      await loadChatSession(state.chats[0].ChatID);
    } else {
      await startNewChat();
    }
  }
}

/* =========================================================
   MESSAGES RENDERING, EDITING, DELETION & FORMATTING
   ========================================================= */
function getMessageImages(msg) {
  if (Array.isArray(msg.generated_images) && msg.generated_images.length > 0) {
    return msg.generated_images;
  }
  if (msg.generated_image) {
    return [msg.generated_image];
  }
  return [];
}

function stepMessageSlide(msgIndex, delta) {
  const msg = state.messages[msgIndex];
  if (!msg) return;
  const imgs = getMessageImages(msg);
  if (imgs.length <= 1) return;
  const current = state.slideIndices[msgIndex] ?? (imgs.length - 1);
  const next = (current + delta + imgs.length) % imgs.length;
  state.slideIndices[msgIndex] = next;

  const imgEl = document.getElementById(`msgSlideImg_${msgIndex}`);
  const counterEl = document.getElementById(`msgSlideCount_${msgIndex}`);
  if (imgEl) imgEl.src = imgs[next];
  if (counterEl) counterEl.textContent = `${next + 1} / ${imgs.length}`;
}

function highlightQuotesInEscaped(escapedStr) {
  return escapedStr
    .replace(/&quot;([\s\S]*?)&quot;/g, '<span class="rp-quote">&quot;$1&quot;</span>')
    .replace(/\u201C([\s\S]*?)\u201D/g, '<span class="rp-quote">\u201C$1\u201D</span>');
}

function formatChatMessageHtml(rawText) {
  const text = String(rawText || '');
  if (!text) return '';

  const paragraphs = text.split('\n');
  const formattedParagraphs = paragraphs.map(line => {
    const trimmed = line.trim();
    if (!trimmed) return '';

    if (trimmed.length >= 2 && trimmed.startsWith('*') && trimmed.endsWith('*')) {
      const escapedLine = escapeHtml(line);
      const withQuotes = highlightQuotesInEscaped(escapedLine);
      return `<span class="rp-action">${withQuotes}</span>`;
    }

    let result = '';
    const regex = /\*([^*]+)\*/g;
    let lastIdx = 0;
    let match;
    while ((match = regex.exec(line)) !== null) {
      if (match.index > lastIdx) {
        const before = escapeHtml(line.slice(lastIdx, match.index));
        result += highlightQuotesInEscaped(before);
      }
      const actionPart = escapeHtml(match[0]);
      result += `<span class="rp-action">${highlightQuotesInEscaped(actionPart)}</span>`;
      lastIdx = regex.lastIndex;
    }
    if (lastIdx < line.length) {
      const tail = escapeHtml(line.slice(lastIdx));
      result += highlightQuotesInEscaped(tail);
    }
    return result;
  });

  return formattedParagraphs.join('\n');
}

function startEditMessage(msgIndex) {
  state.editingMessageIndex = msgIndex;
  renderMessages(false);
  const ta = document.getElementById(`editMsgTextarea_${msgIndex}`);
  if (ta) {
    ta.focus();
    ta.setSelectionRange(ta.value.length, ta.value.length);
  }
}

function startEditUserMessage(msgIndex) {
  startEditMessage(msgIndex);
}

function cancelEditMessage() {
  state.editingMessageIndex = null;
  renderMessages(false);
}

function cancelEditUserMessage() {
  cancelEditMessage();
}

async function submitEditMessage(msgIndex, regenerate) {
  if (!state.activeChatId) return;
  const targetChatId = state.activeChatId;
  const ta = document.getElementById(`editMsgTextarea_${msgIndex}`);
  if (!ta) return;
  const newContent = ta.value.trim();
  if (!newContent) {
    alert('Message cannot be empty.');
    return;
  }

  const saveBtn = document.getElementById(`btnSaveEdit_${msgIndex}`);
  const regenBtn = document.getElementById(`btnRegenEdit_${msgIndex}`);
  if (saveBtn) saveBtn.disabled = true;
  if (regenBtn) {
    regenBtn.disabled = true;
    if (regenerate) regenBtn.textContent = 'Regenerating...';
  }

  if (regenerate) {
    const task = getPendingTaskState(targetChatId);
    task.llm = true;
    updateComposerPendingUI();
    renderChatList();
  }

  try {
    await apiFetch(`/api/chats/${targetChatId}/messages/${msgIndex}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        content: newContent,
        regenerate: Boolean(regenerate)
      })
    });
    if (state.activeChatId === targetChatId) {
      state.editingMessageIndex = null;
      await loadChatSession(targetChatId);
    }
    await loadChats();
  } catch (err) {
    alert('Failed to edit message: ' + err.message);
    if (saveBtn) saveBtn.disabled = false;
    if (regenBtn) {
      regenBtn.disabled = false;
      regenBtn.textContent = 'Save & Regenerate';
    }
  } finally {
    if (regenerate) {
      const task = getPendingTaskState(targetChatId);
      task.llm = false;
      updateComposerPendingUI();
      renderChatList();
      if (state.activeChatId === targetChatId) {
        renderMessages(false);
      }
    }
  }
}

async function submitEditUserMessage(msgIndex, regenerate) {
  return submitEditMessage(msgIndex, regenerate);
}

async function regenerateAssistantMessage(msgIndex) {
  if (!state.activeChatId) return;
  const targetChatId = state.activeChatId;
  const task = getPendingTaskState(targetChatId);
  if (task.llm) return;

  task.llm = true;
  updateComposerPendingUI();
  renderChatList();

  const regenBtn = document.getElementById(`btnMsgRegen_${msgIndex}`);
  if (regenBtn) {
    regenBtn.disabled = true;
    regenBtn.textContent = 'Regenerating...';
  }

  try {
    await apiFetch(`/api/chats/${targetChatId}/messages/${msgIndex}/regenerate`, {
      method: 'POST'
    });
    if (state.activeChatId === targetChatId) {
      state.editingMessageIndex = null;
      await loadChatSession(targetChatId);
    }
  } catch (err) {
    alert('Failed to regenerate assistant message: ' + err.message);
  } finally {
    const doneTask = getPendingTaskState(targetChatId);
    doneTask.llm = false;
    updateComposerPendingUI();
    renderChatList();
    if (state.activeChatId === targetChatId) {
      renderMessages(false);
    }
  }
}

async function deleteChatMessage(msgIndex) {
  if (!state.activeChatId) return;
  const targetChatId = state.activeChatId;
  try {
    const res = await apiFetch(`/api/chats/${targetChatId}/messages/${msgIndex}`, {
      method: 'DELETE'
    });
    if (state.activeChatId === targetChatId) {
      state.editingMessageIndex = null;
      state.messages = res.messages || [];
      renderMessages(false);
    }
  } catch (err) {
    alert('Failed to delete message: ' + err.message);
  }
}

function renderMessages(scrollToBottom = true) {
  const container = document.getElementById('messagesContainer');
  const prevScrollTop = container.scrollTop;
  container.innerHTML = '';
  if (!state.messages.some(msg => msg.role !== 'system')) {
    container.innerHTML = '<h2 class="empty-chat">How can I help you?</h2>';
  }
  const userName = (state.user && state.user.name) ? state.user.name : 'User';

  state.messages.forEach((msg, msgIndex) => {
    if (msg.role === 'system') return;
    const row = document.createElement('div');
    row.className = `msg-row ${msg.role}`;

    const senderLabel = msg.role === 'user' ? userName : 'Assistant';

    let thinkingHtml = '';
    if (msg.role === 'assistant' && msg.thinking && msg.thinking.trim()) {
      thinkingHtml = `
        <details class="thinking-box">
          <summary>
            <span>Thinking Process</span>
            <span style="font-size:0.7rem; opacity:0.75;">Click to expand/collapse</span>
          </summary>
          <div class="thinking-body">${escapeHtml(msg.thinking)}</div>
        </details>
      `;
    }

    let toolCallsHtml = '';
    if (msg.role === 'assistant' && Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
      const toolItemsHtml = msg.tool_calls.map(tc => {
        const tName = escapeHtml(tc.name || 'tool');
        const tServer = escapeHtml(tc.server || 'MCP');
        const tArgs = escapeHtml(JSON.stringify(tc.arguments || {}));
        const tOut = escapeHtml(tc.output || '');
        return `
          <div class="mcp-tool-call-item">
            <div><strong>${tName}</strong> <span class="badge">${tServer}</span></div>
            <div style="font-size:0.74rem; color:var(--text-muted); margin-top:2px;">Args: <code>${tArgs}</code></div>
            ${tOut ? `<div style="margin-top:4px;">${tOut}</div>` : ''}
          </div>
        `;
      }).join('<hr style="border:none; border-top:1px solid var(--think-border); margin:6px 0;" />');

      toolCallsHtml = `
        <details class="thinking-box mcp-tool-box">
          <summary>
            <span>MCP Tool Calls (${msg.tool_calls.length})</span>
            <span style="font-size:0.7rem; opacity:0.75;">Click to expand/collapse</span>
          </summary>
          <div class="thinking-body">${toolItemsHtml}</div>
        </details>
      `;
    }

    let userImgHtml = '';
    if (msg.attached_image) {
      const safeUrl = escapeHtml(msg.attached_image);
      userImgHtml = `<img class="msg-image" src="${safeUrl}" onclick="openFloatingImage('${safeUrl}', 'Attached Image', null, 0)" />`;
    }

    let genImgHtml = '';
    const imgs = getMessageImages(msg);
    if (imgs.length > 0) {
      if (state.slideIndices[msgIndex] === undefined || state.slideIndices[msgIndex] >= imgs.length) {
        state.slideIndices[msgIndex] = imgs.length - 1;
      }
      const curIdx = state.slideIndices[msgIndex];
      const safeGenUrl = escapeHtml(imgs[curIdx]);
      const safePrompt = escapeHtml(msg.image_prompt || '');

      const controlsHtml = imgs.length > 1 ? `
        <div class="slideshow-controls">
          <button class="slide-nav-btn" onclick="stepMessageSlide(${msgIndex}, -1)" title="Previous Image">&larr;</button>
          <span id="msgSlideCount_${msgIndex}" class="slide-counter">${curIdx + 1} / ${imgs.length}</span>
          <button class="slide-nav-btn" onclick="stepMessageSlide(${msgIndex}, 1)" title="Next Image">&rarr;</button>
        </div>
      ` : '';

      genImgHtml = `
        <div class="msg-slideshow">
          <img id="msgSlideImg_${msgIndex}" class="msg-image" src="${safeGenUrl}" data-prompt="${safePrompt}" onclick="openFloatingImageForMessage(${msgIndex})" />
          ${controlsHtml}
        </div>
        ${msg.image_prompt ? `<div class="img-prompt-caption">Prompt: ${safePrompt}</div>` : ''}
      `;
    }
    if (msg.image_error) {
      genImgHtml += `<div class="img-prompt-caption" style="color:var(--danger);">ComfyUI Notice: ${escapeHtml(msg.image_error)}</div>`;
    }

    let bodyHtml = '';
    if ((msg.role === 'user' || msg.role === 'assistant') && state.editingMessageIndex === msgIndex) {
      bodyHtml = `
        <div class="msg-edit-container">
          <textarea id="editMsgTextarea_${msgIndex}" class="msg-edit-textarea">${escapeHtml(msg.content || '')}</textarea>
          <div class="msg-edit-controls">
            <button class="btn btn-sm" onclick="cancelEditMessage()">Cancel</button>
            <button id="btnSaveEdit_${msgIndex}" class="btn btn-sm ${msg.role === 'assistant' ? 'btn-primary' : ''}" onclick="submitEditMessage(${msgIndex}, false)" title="Update message text in-place">Save</button>
            ${msg.role === 'user' ? `<button id="btnRegenEdit_${msgIndex}" class="btn btn-sm btn-primary" onclick="submitEditMessage(${msgIndex}, true)" title="Update message and regenerate AI response from this point">Save &amp; Regenerate</button>` : ''}
          </div>
        </div>
      `;
    } else {
      const actionsHtml = `
        <div class="msg-actions-bar">
          ${msg.edited ? '<span class="msg-edited-tag">(edited)</span>' : ''}
          <button class="msg-edit-btn" onclick="startEditMessage(${msgIndex})" title="Edit message">Edit</button>
          ${msg.role === 'assistant' ? `<button id="btnMsgRegen_${msgIndex}" class="msg-regen-btn" onclick="regenerateAssistantMessage(${msgIndex})" title="Regenerate assistant message from here">Regenerate</button>` : ''}
          <button class="msg-del-btn" onclick="deleteChatMessage(${msgIndex})" title="Delete message">Delete</button>
        </div>
      `;
      bodyHtml = `
        <div class="msg-content">${formatChatMessageHtml(msg.content || '')}</div>
        ${userImgHtml}
        ${genImgHtml}
        ${actionsHtml}
      `;
    }

    row.innerHTML = `
      <div class="msg-col">
        <div class="msg-sender-name">${escapeHtml(senderLabel)}</div>
        <div class="msg-bubble">
          ${thinkingHtml}
          ${toolCallsHtml}
          ${bodyHtml}
        </div>
      </div>
    `;
    container.appendChild(row);
  });

  const activeTask = getPendingTaskState(state.activeChatId);
  if (activeTask.llm || activeTask.image) {
    const statusRow = document.createElement('div');
    statusRow.className = 'pending-status-pill';
    const statusParts = [];
    if (activeTask.llm) statusParts.push(`Assistant is thinking / responding...`);
    if (activeTask.image) statusParts.push('ComfyUI is generating an image...');
    statusRow.innerHTML = `<span>${statusParts.join(' &bull; ')}</span>`;
    container.appendChild(statusRow);
  }

  if (scrollToBottom) {
    container.scrollTop = container.scrollHeight;
  } else {
    container.scrollTop = prevScrollTop;
  }
}

/* =========================================================
   COMPOSER & EXPANDABLE IMAGE GENERATION MENU
   ========================================================= */
function autoResizeMessageInput(el) {
  if (!el) return;
  el.style.height = 'auto';
  const maxHeight = 200;
  const nextHeight = Math.max(44, Math.min(el.scrollHeight, maxHeight));
  el.style.height = nextHeight + 'px';
  el.style.overflowY = el.scrollHeight > maxHeight ? 'auto' : 'hidden';
}

function handleInputKey(e) {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
}

function onAttachImageChanged(e) {
  const file = e.target.files && e.target.files[0] ? e.target.files[0] : null;
  state.attachedFile = file;
  const chip = document.getElementById('attachedFileChip');
  const label = document.getElementById('attachedFileLabel');
  if (label) label.textContent = file ? file.name : '';
  if (chip) chip.style.display = file ? 'inline-flex' : 'none';
}

function clearAttachedImage() {
  state.attachedFile = null;
  const input = document.getElementById('attachImageInput');
  if (input) input.value = '';
  const label = document.getElementById('attachedFileLabel');
  if (label) label.textContent = '';
  const chip = document.getElementById('attachedFileChip');
  if (chip) chip.style.display = 'none';
}

async function sendMessage() {
  const input = document.getElementById('messageInput');
  const text = input.value.trim();
  const targetChatId = state.activeChatId;
  if ((!text && !state.attachedFile) || !targetChatId) return;

  const task = getPendingTaskState(targetChatId);
  if (task.llm) return;
  task.llm = true;
  updateComposerPendingUI();
  renderChatList();

  state.messages.push({ role: 'user', content: text });
  renderMessages();
  input.value = '';
  autoResizeMessageInput(input);

  const formData = new FormData();
  formData.append('message', text);
  if (state.attachedFile) {
    formData.append('image', state.attachedFile);
  }

  clearAttachedImage();

  try {
    await apiFetch(`/api/chats/${targetChatId}/message`, {
      method: 'POST',
      body: formData
    });
    if (state.activeChatId === targetChatId) {
      await loadChatSession(targetChatId);
    }
    await loadChats();
  } catch (err) {
    alert('Error sending message: ' + err.message);
  } finally {
    const doneTask = getPendingTaskState(targetChatId);
    doneTask.llm = false;
    updateComposerPendingUI();
    renderChatList();
    if (state.activeChatId === targetChatId) {
      renderMessages(false);
    }
  }
}

async function triggerManualImage() {
  if (!state.activeChatId) return;
  const targetChatId = state.activeChatId;
  const task = getPendingTaskState(targetChatId);
  if (task.image) return;
  task.image = true;
  updateComposerPendingUI();
  renderChatList();
  renderMessages();

  try {
    const res = await apiFetch(`/api/chats/${targetChatId}/generate-image`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'context' })
    });
    if (!res.success) {
      alert('ComfyUI Error: ' + (res.error || 'Failed to generate image. Ensure ComfyUI is running.'));
    } else if (state.activeChatId === targetChatId) {
      await loadChatSession(targetChatId);
    }
  } catch (err) {
    alert('Failed to generate image: ' + err.message);
  } finally {
    const doneTask = getPendingTaskState(targetChatId);
    doneTask.image = false;
    updateComposerPendingUI();
    renderChatList();
    if (state.activeChatId === targetChatId) {
      renderMessages(false);
    }
  }
}

/* =========================================================
   THINKING & ADAPTER CONFIGURATION
   ========================================================= */
async function loadAdaptersAndThinking() {
  const data = await apiFetch('/api/adapters');
  const sel = document.getElementById('adapterSelect');
  if (sel) {
    sel.innerHTML = '';
    (data.adapters || []).forEach(name => {
      const opt = document.createElement('option');
      opt.value = name;
      opt.textContent = name;
      if (name === data.active_adapter) opt.selected = true;
      sel.appendChild(opt);
    });
  }
  const thinkToggle = document.getElementById('thinkToggle');
  if (thinkToggle) thinkToggle.checked = Boolean(data.think);

  const excludePast = data.exclude_past_thinking_from_context !== undefined
    ? Boolean(data.exclude_past_thinking_from_context)
    : true;
  const drawerExcl = document.getElementById('drawerExcludePastThinking');
  const cfgExcl = document.getElementById('cfgExcludePastThinking');
  if (drawerExcl) drawerExcl.checked = excludePast;
  if (cfgExcl) cfgExcl.checked = excludePast;

  const sysInput = document.getElementById('systemPromptInput');
  const assistInput = document.getElementById('assistantGenInput');
  const customInput = document.getElementById('customThinkPrefixInput');
  const previewBox = document.getElementById('turnPreviewBox');

  if (sysInput) sysInput.value = data.system_prompt || '';
  if (assistInput) assistInput.value = data.assistant_gen || '';
  if (customInput) customInput.value = data.custom_thinking_instructions || '';
  if (previewBox) previewBox.textContent = data.example_turn_preview || '';
}

function onExcludePastThinkingToggled(checked) {
  const drawerExcl = document.getElementById('drawerExcludePastThinking');
  const cfgExcl = document.getElementById('cfgExcludePastThinking');
  if (drawerExcl) drawerExcl.checked = Boolean(checked);
  if (cfgExcl) cfgExcl.checked = Boolean(checked);
  saveThinkingConfig();
}

async function onAdapterChanged() {
  const adapterName = document.getElementById('adapterSelect').value;
  const data = await apiFetch('/api/thinking', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      think: document.getElementById('thinkToggle').checked,
      exclude_past_thinking_from_context: document.getElementById('drawerExcludePastThinking').checked,
      system_prompt: document.getElementById('systemPromptInput').value,
      adapter_name: adapterName,
      custom_thinking_instructions: document.getElementById('customThinkPrefixInput').value
    })
  });
  document.getElementById('assistantGenInput').value = data.assistant_gen || '';
  document.getElementById('turnPreviewBox').textContent = data.example_turn_preview || '';
}

async function saveThinkingConfig() {
  const excludePast = document.getElementById('drawerExcludePastThinking').checked;
  const cfgExcl = document.getElementById('cfgExcludePastThinking');
  if (cfgExcl) cfgExcl.checked = excludePast;

  const payload = {
    think: document.getElementById('thinkToggle').checked,
    exclude_past_thinking_from_context: excludePast,
    system_prompt: document.getElementById('systemPromptInput').value,
    adapter_name: document.getElementById('adapterSelect').value,
    assistant_gen: document.getElementById('assistantGenInput').value,
    custom_thinking_instructions: document.getElementById('customThinkPrefixInput').value
  };
  const data = await apiFetch('/api/thinking', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const previewBox = document.getElementById('turnPreviewBox');
  if (previewBox) previewBox.textContent = data.example_turn_preview || '';
}

/* =========================================================
   UNIFIED TABBED SETTINGS MODAL
   ========================================================= */
function openUnifiedSettings(tabName = 'profile') {
  closeMobileSidebar();

  loadConfigAndStatus();
  loadWorkflows();
  loadAdaptersAndThinking();
  loadMcpServers();

  switchSettingsTab(tabName || 'profile');

  const statusEl = document.getElementById('settingsSaveStatus');
  if (statusEl) statusEl.textContent = '';

  document.getElementById('settingsModal').classList.add('open');
}

function switchSettingsTab(tabName) {
  state.activeSettingsTab = tabName;

  document.querySelectorAll('.settings-tab-btn').forEach(btn => {
    const isTarget = btn.getAttribute('data-tab') === tabName;
    btn.classList.toggle('active', isTarget);
    if (isTarget && typeof btn.scrollIntoView === 'function') {
      btn.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    }
  });

  document.querySelectorAll('.settings-tab-panel').forEach(panel => {
    panel.classList.toggle('active', panel.id === `tabPanel_${tabName}`);
  });

}

function onSettingsBackdropClick(e) {
  if (e.target && e.target.id === 'settingsModal') {
    closeSettingsModal();
  }
}

function closeSettingsModal() {
  document.getElementById('settingsModal').classList.remove('open');
}

// Aliases for convenience and compatibility
function openSettingsModal() {
  openUnifiedSettings(state.activeSettingsTab || 'profile');
}
function openUserProfileModal() {
  openUnifiedSettings('profile');
}
/* =========================================================
   RUNTIME CONFIG & COMFYUI WORKFLOWS
   ========================================================= */
async function loadConfigAndStatus() {
  const cfg = await apiFetch('/api/config');
  document.getElementById('cfgLlmUrl').value = cfg.llm_base_url || 'http://127.0.0.1:5001';
  document.getElementById('cfgLlmMode').value = cfg.llm_api_mode || 'auto';
  document.getElementById('cfgTemp').value = cfg.temperature ?? 0.7;
  document.getElementById('cfgMaxTokens').value = cfg.max_tokens ?? 1024;
  document.getElementById('cfgAutoImageTool').checked = Boolean(cfg.enable_auto_image_tool);
  document.getElementById('cfgTruncateImgContext').checked = cfg.truncate_image_prompts_from_context !== undefined
    ? Boolean(cfg.truncate_image_prompts_from_context)
    : true;
  const excludePast = cfg.exclude_past_thinking_from_context !== undefined
    ? Boolean(cfg.exclude_past_thinking_from_context)
    : true;
  document.getElementById('cfgExcludePastThinking').checked = excludePast;
  document.getElementById('drawerExcludePastThinking').checked = excludePast;
  document.getElementById('cfgComfyUrl').value = cfg.comfy_base_url || 'http://127.0.0.1:8188';
  document.getElementById('cfgNegPrompt').value = cfg.negative_prompt || '';
  document.getElementById('cfgImgW').value = cfg.image_width ?? 512;
  document.getElementById('cfgImgH').value = cfg.image_height ?? 768;

  document.getElementById('cfgImgPromptSystem').value = cfg.image_prompt_system || '';
  const cases = cfg.image_case_prompts || {};
  document.getElementById('cfgCaseContext').value = cases.context || '';
  document.getElementById('cfgCaseCustom').value = cases.custom || '';

  updateStatusDots(cfg.status || {});
}

function updateStatusDots(status) {
  const llmDot = document.getElementById('llmDot');
  const comfyDot = document.getElementById('comfyDot');
  const mcpDot = document.getElementById('mcpDot');
  if (llmDot) llmDot.className = 'dot ' + (status.llm_online ? 'online' : 'offline');
  if (comfyDot) comfyDot.className = 'dot ' + (status.comfy_online ? 'online' : 'offline');
  if (mcpDot && status.mcp_online !== undefined) {
    mcpDot.className = 'dot ' + (status.mcp_online ? 'online' : 'offline');
  }
}

async function loadWorkflows() {
  state.workflows = await apiFetch('/api/comfy/workflows');
  renderWorkflowsList();
}

function renderWorkflowsList() {
  const container = document.getElementById('workflowsList');
  if (!container) return;
  container.innerHTML = '';
  state.workflows.forEach(wf => {
    const div = document.createElement('div');
    div.className = 'wf-item' + (wf.IsDefault ? ' active' : '');
    div.innerHTML = `
      <div style="min-width:0; overflow:hidden;">
        <strong style="font-size:0.84rem;">${escapeHtml(wf.Name)}</strong>
        <span style="font-size:0.74rem; color:var(--text-muted); margin-left:8px;">${escapeHtml(wf.FilePath)}</span>
        ${wf.IsDefault ? '<span class="badge" style="margin-left:8px;">Active</span>' : ''}
      </div>
      <div style="display:flex; gap:6px; flex-shrink:0;">
        ${!wf.IsDefault ? `<button class="btn btn-xs" onclick="activateWorkflow(${wf.WorkflowID})">Set Active</button>` : ''}
        <button class="del-btn" onclick="removeWorkflow(${wf.WorkflowID})" title="Remove workflow">&times;</button>
      </div>
    `;
    container.appendChild(div);
  });
}

async function uploadComfyWorkflow(e) {
  const file = e.target.files[0];
  if (!file) return;
  const formData = new FormData();
  formData.append('file', file);
  formData.append('name', file.name.replace(/\.json$/i, ''));
  try {
    const res = await apiFetch('/api/comfy/workflows/upload', {
      method: 'POST',
      body: formData
    });
    state.workflows = res.workflows || [];
    renderWorkflowsList();
  } catch (err) {
    alert('Failed to upload workflow: ' + err.message);
  } finally {
    e.target.value = '';
  }
}

async function activateWorkflow(id) {
  const res = await apiFetch(`/api/comfy/workflows/${id}/activate`, { method: 'POST' });
  state.workflows = res.workflows || [];
  renderWorkflowsList();
}

async function removeWorkflow(id) {
  const res = await apiFetch(`/api/comfy/workflows/${id}`, { method: 'DELETE' });
  state.workflows = res.workflows || [];
  renderWorkflowsList();
}

async function saveUnifiedSettings() {
  const saveBtn = document.getElementById('saveAllSettingsBtn');
  const statusEl = document.getElementById('settingsSaveStatus');
  if (saveBtn) saveBtn.disabled = true;

  try {
    const newUserName = document.getElementById('cfgUserName').value.trim() || 'User';
    const newUserDesc = document.getElementById('cfgUserDesc').value;

    await apiFetch('/api/user', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: newUserName,
        profile_description: newUserDesc
      })
    });

    await saveThinkingConfig();
    await saveInternalMcpConfig();

    const excludePast = document.getElementById('cfgExcludePastThinking').checked;
    const cfgRes = await apiFetch('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        llm_base_url: document.getElementById('cfgLlmUrl').value,
        llm_api_mode: document.getElementById('cfgLlmMode').value,
        temperature: parseFloat(document.getElementById('cfgTemp').value),
        max_tokens: parseInt(document.getElementById('cfgMaxTokens').value, 10),
        enable_auto_image_tool: document.getElementById('cfgAutoImageTool').checked,
        truncate_image_prompts_from_context: document.getElementById('cfgTruncateImgContext').checked,
        exclude_past_thinking_from_context: excludePast,
        comfy_base_url: document.getElementById('cfgComfyUrl').value,
        negative_prompt: document.getElementById('cfgNegPrompt').value,
        image_width: parseInt(document.getElementById('cfgImgW').value, 10),
        image_height: parseInt(document.getElementById('cfgImgH').value, 10),
        image_prompt_system: document.getElementById('cfgImgPromptSystem').value,
        image_case_prompts: {
          context: document.getElementById('cfgCaseContext').value,
          custom: document.getElementById('cfgCaseCustom').value
        }
      })
    });

    updateStatusDots(cfgRes.status || {});
    await loadUser();
    renderMessages(false);
    closeSettingsModal();
  } catch (err) {
    alert('Failed to save settings: ' + err.message);
    if (statusEl) statusEl.textContent = '';
  } finally {
    if (saveBtn) saveBtn.disabled = false;
  }
}

/* =========================================================
   MCP SERVERS (INTERNAL & EXTERNAL IP / JSON)
   ========================================================= */
async function loadMcpServers() {
  try {
    const data = await apiFetch('/api/mcp/servers');
    applyMcpState(data);
  } catch (err) {
    console.warn('Could not load MCP servers:', err);
  }
}

function applyMcpState(data) {
  if (!data) return;
  state.mcp = data;
  const internal = data.internal || {};

  const elEnabled = document.getElementById('mcpInternalEnabled');
  const elImg = document.getElementById('mcpToolImageGen');
  const elSearch = document.getElementById('mcpToolWebSearch');
  const elMath = document.getElementById('mcpToolMath');
  const elSearchProvider = document.getElementById('mcpSearchProvider');
  const elSafeSearch = document.getElementById('mcpSafeSearch');
  const elSearchUrl = document.getElementById('mcpCustomSearchUrl');
  const cfgAutoImg = document.getElementById('cfgAutoImageTool');

  if (elEnabled) elEnabled.checked = Boolean(internal.enabled);
  if (elImg) elImg.checked = Boolean(internal.enable_image_generation);
  if (cfgAutoImg) cfgAutoImg.checked = Boolean(internal.enable_image_generation);
  if (elSearch) elSearch.checked = Boolean(internal.enable_web_search);
  if (elMath) elMath.checked = Boolean(internal.enable_math);
  if (elSearchProvider) elSearchProvider.value = internal.search_provider || 'duckduckgo';
  if (elSafeSearch) elSafeSearch.value = internal.safe_search || 'moderate';
  if (elSearchUrl) elSearchUrl.value = internal.custom_search_url || '';

  const mcpDot = document.getElementById('mcpDot');
  if (mcpDot) {
    const anyOnline = Boolean(internal.enabled) ||
      (Array.isArray(data.external_servers) && data.external_servers.some(s => s.enabled && s.online));
    mcpDot.className = 'dot ' + (anyOnline ? 'online' : 'offline');
  }

  renderExternalMcpServers();
}

async function saveInternalMcpConfig() {
  const elEnabled = document.getElementById('mcpInternalEnabled');
  const elImg = document.getElementById('mcpToolImageGen');
  const elSearch = document.getElementById('mcpToolWebSearch');
  const elMath = document.getElementById('mcpToolMath');
  const elSearchProvider = document.getElementById('mcpSearchProvider');
  const elSafeSearch = document.getElementById('mcpSafeSearch');
  const elSearchUrl = document.getElementById('mcpCustomSearchUrl');
  const cfgAutoImg = document.getElementById('cfgAutoImageTool');

  if (!elEnabled) return;
  if (cfgAutoImg && elImg) {
    cfgAutoImg.checked = elImg.checked;
  }

  try {
    const data = await apiFetch('/api/mcp/internal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        enabled: elEnabled.checked,
        enable_image_generation: elImg ? elImg.checked : true,
        enable_web_search: elSearch ? elSearch.checked : true,
        enable_math: elMath ? elMath.checked : true,
        search_provider: elSearchProvider ? elSearchProvider.value : 'duckduckgo',
        safe_search: elSafeSearch ? elSafeSearch.value : 'moderate',
        custom_search_url: elSearchUrl ? elSearchUrl.value.trim() : ''
      })
    });
    applyMcpState(data);
  } catch (err) {
    console.error('Failed to save internal MCP config:', err);
  }
}

function renderExternalMcpServers() {
  const container = document.getElementById('externalMcpServersList');
  if (!container) return;
  const servers = (state.mcp && Array.isArray(state.mcp.external_servers)) ? state.mcp.external_servers : [];
  container.innerHTML = '';

  if (servers.length === 0) {
    container.innerHTML = `
      <div style="font-size:0.78rem; color:var(--text-muted); padding:8px 4px;">
        No external MCP servers connected yet. Enter an IP address / URL or import a JSON config above.
      </div>
    `;
    return;
  }

  servers.forEach(srv => {
    const div = document.createElement('div');
    div.className = 'wf-item mcp-server-item' + (srv.online && srv.enabled ? ' active' : '');
    const toolsList = Array.isArray(srv.tools) ? srv.tools : [];
    const endpointLabel = srv.transport === 'stdio' ? srv.command : srv.origin;

    div.innerHTML = `
      <div style="min-width:0; flex:1;">
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
          <i class="dot ${srv.online ? 'online' : 'offline'}"></i>
          <strong style="font-size:0.85rem;">${escapeHtml(srv.name)}</strong>
          <span class="badge">${escapeHtml((srv.transport || 'http').toUpperCase())}</span>
          <span style="font-size:0.74rem; color:var(--text-muted);">${escapeHtml(endpointLabel)}</span>
        </div>
        <div style="font-size:0.74rem; color:var(--text-secondary); margin-top:4px;">
          ${toolsList.length > 0
            ? '<div class="tool-grants">Available to chat</div>'
            : (srv.transport === 'stdio' ? 'Refresh to review and launch the command.' : 'No tools discovered')
          }
        </div>
      </div>
      <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
        <button type="button" class="btn btn-xs ${srv.enabled ? 'btn-primary' : ''}" onclick="toggleExternalMcpServer('${escapeHtml(srv.id)}')">
          ${srv.enabled ? 'Enabled' : 'Disabled'}
        </button>
        <button type="button" class="btn btn-xs" onclick="refreshExternalMcpServer('${escapeHtml(srv.id)}')" title="Re-probe server &amp; refresh tools">
          Refresh
        </button>
        <button type="button" class="del-btn" onclick="deleteExternalMcpServer('${escapeHtml(srv.id)}')" title="Remove server">&times;</button>
      </div>
    `;
    for (const tool of toolsList) {
      const label = document.createElement('label');
      label.className = 'check-row';
      label.title = tool.description || '';
      const box = document.createElement('input');
      box.type = 'checkbox';
      box.checked = (srv.grants || []).includes(tool.name);
      box.onchange = async () => {
        box.disabled = true;
        try {
          applyMcpState(await apiFetch(`/api/mcp/servers/${encodeURIComponent(srv.id)}/grant`, {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({name: tool.name, allow: box.checked})
          }));
        } catch (error) {
          box.checked = !box.checked;
          box.disabled = false;
          alert(error.message);
        }
      };
      label.append(box, document.createTextNode(tool.name));
      div.querySelector('.tool-grants').append(label);
    }
    container.appendChild(div);
  });
}

async function connectExternalMcpByIp() {
  const ipEl = document.getElementById('mcpExtIpInput');
  const nameEl = document.getElementById('mcpExtNameInput');
  const btn = document.getElementById('btnConnectMcpIp');
  const ipVal = (ipEl ? ipEl.value : '').trim();
  const nameVal = (nameEl ? nameEl.value : '').trim();

  if (!ipVal) {
    alert('Please enter an IP address (e.g. 192.168.1.50:8001) or MCP URL.');
    return;
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Connecting...';
  }

  try {
    const res = await apiFetch('/api/mcp/servers/ip', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ip_or_url: ipVal,
        name: nameVal
      })
    });
    if (ipEl) ipEl.value = '';
    if (nameEl) nameEl.value = '';
    applyMcpState(res.mcp);
  } catch (err) {
    alert('Failed to connect MCP server: ' + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = '+ Connect IP / URL';
    }
  }
}

async function connectExternalMcpByJson() {
  const jsonEl = document.getElementById('mcpExtJsonInput');
  const btn = document.getElementById('btnConnectMcpJson');
  const rawJson = (jsonEl ? jsonEl.value : '').trim();

  if (!rawJson) {
    alert('Please paste a valid MCP JSON configuration.');
    return;
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Importing...';
  }

  try {
    const res = await apiFetch('/api/mcp/servers/json', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ json_config: rawJson })
    });
    if (jsonEl) jsonEl.value = '';
    applyMcpState(res.mcp);
  } catch (err) {
    alert('Failed to import MCP JSON config: ' + err.message);
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = '+ Import JSON Config';
    }
  }
}

async function uploadExternalMcpJsonFile(e) {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const formData = new FormData();
  formData.append('file', file);

  try {
    const res = await apiFetch('/api/mcp/servers/upload', {
      method: 'POST',
      body: formData
    });
    applyMcpState(res.mcp);
  } catch (err) {
    alert('Failed to upload MCP JSON file: ' + err.message);
  } finally {
    e.target.value = '';
  }
}

async function toggleExternalMcpServer(serverId) {
  try {
    const data = await apiFetch(`/api/mcp/servers/${encodeURIComponent(serverId)}/toggle`, {
      method: 'POST'
    });
    applyMcpState(data);
  } catch (err) {
    alert('Failed to toggle MCP server: ' + err.message);
  }
}

async function refreshExternalMcpServer(serverId) {
  try {
    const data = await apiFetch(`/api/mcp/servers/${encodeURIComponent(serverId)}/refresh`, {
      method: 'POST'
    });
    applyMcpState(data);
  } catch (err) {
    alert('Failed to refresh MCP server: ' + err.message);
  }
}

async function deleteExternalMcpServer(serverId) {
  try {
    const data = await apiFetch(`/api/mcp/servers/${encodeURIComponent(serverId)}`, {
      method: 'DELETE'
    });
    applyMcpState(data);
  } catch (err) {
    alert('Failed to remove MCP server: ' + err.message);
  }
}

async function runMcpQuickTest() {
  const toolSel = document.getElementById('mcpQuickTestTool');
  const inputEl = document.getElementById('mcpQuickTestInput');
  const outBox = document.getElementById('mcpTestResultBox');
  const btn = document.getElementById('btnRunMcpTest');

  const toolName = toolSel ? toolSel.value : 'math_calculate';
  const rawVal = (inputEl ? inputEl.value : '').trim();
  if (!rawVal) {
    alert('Enter a test expression, search query, or scene prompt.');
    return;
  }

  let args = {};
  if (toolName === 'math_calculate') {
    args = { expression: rawVal };
  } else if (toolName === 'web_search') {
    args = { query: rawVal, max_results: 4 };
  } else if (toolName === 'generate_image') {
    args = { scene_description: rawVal, shot_type: 'custom' };
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Running...';
  }
  if (outBox) {
    outBox.style.display = 'block';
    outBox.textContent = `Calling ${toolName}...`;
  }

  try {
    const res = await apiFetch('/api/mcp/tools/test', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        tool_name: toolName,
        arguments: args,
        chat_id: state.activeChatId
      })
    });
    if (outBox) {
      outBox.textContent = res.text || JSON.stringify(res, null, 2);
    }
  } catch (err) {
    if (outBox) {
      outBox.textContent = 'Error: ' + err.message;
    }
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'Run';
    }
  }
}

/* =========================================================
   FLOATING IMAGE VIEWER & SAME-PROMPT REGENERATION
   ========================================================= */
function openFloatingImageForMessage(msgIndex) {
  const msg = state.messages[msgIndex];
  if (!msg) return;
  const imgs = getMessageImages(msg);
  if (imgs.length === 0) return;
  const startIdx = state.slideIndices[msgIndex] ?? (imgs.length - 1);

  state.viewer = {
    messageIndex: msgIndex,
    slideIndex: startIdx,
    images: imgs,
    prompt: msg.image_prompt || ''
  };
  renderFloatingViewer();
  document.getElementById('floatingImageWindow').classList.add('open');
}

function openFloatingImage(src, caption = '', msgIndex = null, slideIdx = 0) {
  state.viewer = {
    messageIndex: msgIndex,
    slideIndex: slideIdx,
    images: [src],
    prompt: caption
  };
  renderFloatingViewer();
  document.getElementById('floatingImageWindow').classList.add('open');
}

function renderFloatingViewer() {
  const { messageIndex, slideIndex, images, prompt } = state.viewer;
  const img = document.getElementById('floatingImageEl');
  const cap = document.getElementById('floatingImageCaption');
  const regenBtn = document.getElementById('floatingRegenBtn');
  const slideBar = document.getElementById('floatingSlideBar');
  const slideCounter = document.getElementById('floatingSlideCounter');

  const safeIdx = Math.max(0, Math.min(images.length - 1, slideIndex));
  state.viewer.slideIndex = safeIdx;
  img.src = images[safeIdx] || '';

  cap.textContent = prompt ? `Prompt: ${prompt}` : '';
  cap.style.display = prompt ? 'block' : 'none';

  if (messageIndex !== null && messageIndex !== undefined) {
    regenBtn.style.display = 'inline-flex';
  } else {
    regenBtn.style.display = 'none';
  }

  if (images.length > 1) {
    slideBar.style.display = 'flex';
    slideCounter.textContent = `${safeIdx + 1} / ${images.length}`;
  } else {
    slideBar.style.display = 'none';
  }
}

function stepFloatingSlide(delta) {
  const { images, messageIndex } = state.viewer;
  if (!images || images.length <= 1) return;
  const next = (state.viewer.slideIndex + delta + images.length) % images.length;
  state.viewer.slideIndex = next;
  if (messageIndex !== null && messageIndex !== undefined) {
    state.slideIndices[messageIndex] = next;
    const msgImgEl = document.getElementById(`msgSlideImg_${messageIndex}`);
    const msgCountEl = document.getElementById(`msgSlideCount_${messageIndex}`);
    if (msgImgEl) msgImgEl.src = images[next];
    if (msgCountEl) msgCountEl.textContent = `${next + 1} / ${images.length}`;
  }
  renderFloatingViewer();
}

async function regenerateSamePromptFromViewer() {
  const { messageIndex, prompt } = state.viewer;
  if (messageIndex === null || messageIndex === undefined || !state.activeChatId) return;
  const targetChatId = state.activeChatId;

  const btn = document.getElementById('floatingRegenBtn');
  const origText = btn.textContent;
  btn.disabled = true;
  btn.textContent = 'Generating...';

  const task = getPendingTaskState(targetChatId);
  task.image = true;
  updateComposerPendingUI();
  renderChatList();

  try {
    const res = await apiFetch(`/api/chats/${targetChatId}/regenerate-image`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message_index: messageIndex,
        prompt: prompt
      })
    });

    if (!res.success) {
      alert('ComfyUI Error: ' + (res.error || 'Failed to generate image.'));
      return;
    }

    if (state.activeChatId === targetChatId) {
      await loadChatSession(targetChatId);
      const updatedMsg = state.messages[messageIndex];
      const updatedImgs = getMessageImages(updatedMsg);
      state.slideIndices[messageIndex] = updatedImgs.length - 1;
      renderMessages(false);

      state.viewer.images = updatedImgs;
      state.viewer.slideIndex = updatedImgs.length - 1;
      renderFloatingViewer();
    }
  } catch (err) {
    alert('Failed to generate image: ' + err.message);
  } finally {
    const doneTask = getPendingTaskState(targetChatId);
    doneTask.image = false;
    updateComposerPendingUI();
    renderChatList();
    btn.disabled = false;
    btn.textContent = origText;
  }
}

function closeFloatingImage() {
  const win = document.getElementById('floatingImageWindow');
  if (win) win.classList.remove('open');
}

// Make Floating Image Window Draggable (Mouse & Touch)
(function initDraggableFloatingWindow() {
  let isDragging = false;
  let offsetX = 0;
  let offsetY = 0;

  function startDrag(clientX, clientY, win) {
    isDragging = true;
    const rect = win.getBoundingClientRect();
    win.style.transform = 'none';
    win.style.left = rect.left + 'px';
    win.style.top = rect.top + 'px';
    offsetX = clientX - rect.left;
    offsetY = clientY - rect.top;
  }

  function moveDrag(clientX, clientY, win) {
    if (!isDragging) return;
    const x = Math.max(0, Math.min(window.innerWidth - 100, clientX - offsetX));
    const y = Math.max(0, Math.min(window.innerHeight - 60, clientY - offsetY));
    win.style.left = x + 'px';
    win.style.top = y + 'px';
  }

  window.addEventListener('DOMContentLoaded', () => {
    const win = document.getElementById('floatingImageWindow');
    const header = document.getElementById('floatingImageHeader');
    if (!win || !header) return;

    header.addEventListener('mousedown', (e) => {
      if (e.target.tagName === 'BUTTON') return;
      startDrag(e.clientX, e.clientY, win);
    });
    window.addEventListener('mousemove', (e) => moveDrag(e.clientX, e.clientY, win));
    window.addEventListener('mouseup', () => { isDragging = false; });

    header.addEventListener('touchstart', (e) => {
      if (e.target.tagName === 'BUTTON' || !e.touches[0]) return;
      startDrag(e.touches[0].clientX, e.touches[0].clientY, win);
    }, { passive: true });
    window.addEventListener('touchmove', (e) => {
      if (!isDragging || !e.touches[0]) return;
      moveDrag(e.touches[0].clientX, e.touches[0].clientY, win);
    }, { passive: true });
    window.addEventListener('touchend', () => { isDragging = false; });

    window.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeFloatingImage();
      }
    });
  });
})();

function escapeHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

window.addEventListener('DOMContentLoaded', initApp);

const approval = document.getElementById('mcpApproval');
let activeApproval = null;
approval.addEventListener('close', async () => {
  const id = activeApproval;
  activeApproval = null;
  if (!id) return;
  try {
    await apiFetch(`/api/mcp/approvals/${id}`, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({allow: approval.returnValue === 'allow'})
    });
  } catch (error) {
    alert(error.message);
  }
});

async function checkApprovals() {
  try {
    if (document.hidden) return;
    const pending = await apiFetch('/api/mcp/approvals', {cache: 'no-store'});
    if (activeApproval && !pending.some(item => item.id === activeApproval)) {
      activeApproval = null;
      approval.close();
      return;
    }
    if (activeApproval || !pending.length) return;
    const item = pending[0];
    document.getElementById('approvalSummary').textContent = [item.source, item.server, item.tool].join(' · ');
    document.getElementById('approvalDetails').textContent = JSON.stringify(item.arguments, null, 2);
    activeApproval = item.id;
    approval.returnValue = 'deny';
    approval.showModal();
  } catch {
    // The server expires unanswered requests even when the UI is offline.
  } finally {
    setTimeout(checkApprovals, 2500);
  }
}
checkApprovals();
