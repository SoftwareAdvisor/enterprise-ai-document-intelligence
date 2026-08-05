/**
 * AI Document Intelligence Platform - Frontend Logic
 */
const API = '/api';
let documents = [];
let selectedDocId = null;
let activeTab = 'chat';
let llmConfigured = true;  // updated from /health on startup

// === Utility Functions ===

function $(sel) { return document.querySelector(sel); }
function $$(sel) { return document.querySelectorAll(sel); }

function toast(message, type = 'info') {
    const container = $('#toastContainer');
    const el = document.createElement('div');
    el.className = `toast ${type}`;
    el.textContent = message;
    container.appendChild(el);
    setTimeout(() => { el.style.opacity = '0'; setTimeout(() => el.remove(), 300); }, 4000);
}

function formatSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1048576) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1048576).toFixed(1) + ' MB';
}

function getFileType(filename) {
    const ext = filename.split('.').pop().toLowerCase();
    const map = {pdf:'pdf', docx:'word', doc:'word', xlsx:'excel', xls:'excel',
                 md:'markdown', markdown:'markdown', txt:'text',
                 html:'html', htm:'html', csv:'csv'};
    return map[ext] || 'text';
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// === Tab Management ===

$$('.tab').forEach(tab => {
    tab.addEventListener('click', () => {
        const target = tab.dataset.tab;
        $$('.tab').forEach(t => t.classList.remove('active'));
        $$('.tab-content').forEach(c => c.classList.remove('active'));
        tab.classList.add('active');
        $(`#tab-${target}`).classList.add('active');
        activeTab = target;

        if (target === 'summary' && selectedDocId) {
            loadSummary(selectedDocId);
        }
    });
});

// === Sidebar Toggle ===

$('#sidebarToggle').addEventListener('click', () => {
    $('#sidebar').classList.toggle('collapsed');
});

// === Document List ===

async function loadDocuments() {
    try {
        const res = await fetch(`${API}/documents`);
        const data = await res.json();
        documents = data.documents || [];
        renderDocList();
        renderDocSelector();
        updateLLMStatus();
    } catch (e) {
        console.error('Failed to load documents:', e);
    }
}

function renderDocList() {
    const list = $('#docList');
    const empty = $('#docEmpty');
    $('#docCount').textContent = documents.length;

    if (documents.length === 0) {
        list.innerHTML = '';
        list.appendChild(empty);
        return;
    }

    list.innerHTML = '';
    documents.forEach(doc => {
        const item = document.createElement('div');
        item.className = 'doc-item';
        if (doc.id === selectedDocId) item.classList.add('active');
        if (doc.status === 'processing') item.classList.add('processing');

        const fileType = getFileType(doc.filename);
        const meta = [];
        if (doc.page_count) meta.push(doc.page_count + ' pages');
        if (doc.chunk_count) meta.push(doc.chunk_count + ' chunks');
        if (doc.file_size) meta.push(formatSize(doc.file_size));

        item.innerHTML = `
            <div class="doc-icon ${fileType}">${fileType.slice(0,3)}</div>
            <div class="doc-info">
                <div class="doc-name">${escapeHtml(doc.filename)}</div>
                <div class="doc-meta">${meta.join(' \u00b7 ') || 'Processing...'}</div>
            </div>
            <button class="doc-delete" title="Delete">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>
                </svg>
            </button>
        `;

        item.addEventListener('click', (e) => {
            if (e.target.closest('.doc-delete')) return;
            selectDocument(doc.id);
        });

        item.querySelector('.doc-delete').addEventListener('click', (e) => {
            e.stopPropagation();
            deleteDocument(doc.id);
        });

        list.appendChild(item);
    });
}

function renderDocSelector() {
    const sel = $('#docSelector');
    sel.innerHTML = '<option value="">All Documents</option>';
    documents.forEach(doc => {
        const opt = document.createElement('option');
        opt.value = doc.id;
        opt.textContent = doc.filename;
        sel.appendChild(opt);
    });
    if (selectedDocId) sel.value = selectedDocId;
}

function selectDocument(docId) {
    selectedDocId = docId === '' ? null : docId;
    renderDocList();
    $('#docSelector').value = docId;
    if (activeTab === 'summary' && selectedDocId) {
        loadSummary(selectedDocId);
    }
}

$('#docSelector').addEventListener('change', (e) => {
    selectDocument(e.target.value);
});

async function deleteDocument(docId) {
    if (!confirm('Delete this document and all its indexed content?')) return;

    try {
        await fetch(`${API}/documents/${docId}`, { method: 'DELETE' });
        toast('Document deleted', 'success');
        if (selectedDocId === docId) selectedDocId = null;
        await loadDocuments();
    } catch (e) {
        toast('Failed to delete document', 'error');
    }
}

// === File Upload ===

const uploadZone = $('#uploadZone');
const fileInput = $('#fileInput');

uploadZone.addEventListener('click', () => fileInput.click());

uploadZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadZone.classList.add('dragover');
});

uploadZone.addEventListener('dragleave', () => {
    uploadZone.classList.remove('dragover');
});

uploadZone.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadZone.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) uploadFile(files[0]);
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) uploadFile(e.target.files[0]);
});

async function uploadFile(file) {
    const formData = new FormData();
    formData.append('file', file);

    // Add processing state
    const tempDoc = {
        id: 'temp_' + Date.now(),
        filename: file.name,
        file_type: getFileType(file.name),
        file_size: file.size,
        status: 'processing',
        chunk_count: 0,
        uploaded_at: new Date().toISOString()
    };
    documents.unshift(tempDoc);
    renderDocList();

    toast(`Uploading ${file.name}...`, 'info');

    try {
        const res = await fetch(`${API}/documents/upload`, {
            method: 'POST',
            body: formData
        });
        const data = await res.json();

        if (data.status === 'failed') {
            toast(`Failed: ${data.message}`, 'error');
            documents = documents.filter(d => d.id !== tempDoc.id);
        } else {
            toast(data.message, 'success');
        }

        await loadDocuments();
    } catch (e) {
        toast('Upload failed', 'error');
        documents = documents.filter(d => d.id !== tempDoc.id);
        renderDocList();
    }
}

// === URL Import ===

$('#urlBtn').addEventListener('click', () => {
    $('#urlModal').style.display = 'flex';
    $('#urlInput').focus();
});

$('#urlModalClose').addEventListener('click', () => $('#urlModal').style.display = 'none');
$('#urlModalCancel').addEventListener('click', () => $('#urlModal').style.display = 'none');
$('#urlModalSubmit').addEventListener('click', async () => {
    const url = $('#urlInput').value.trim();
    if (!url) return;

    $('#urlModal').style.display = 'none';
    toast('Fetching web page...', 'info');

    try {
        const res = await fetch(`${API}/documents/upload-url`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url })
        });
        const data = await res.json();

        if (data.status === 'failed') {
            toast(`Failed: ${data.message}`, 'error');
        } else {
            toast(data.message, 'success');
        }
        await loadDocuments();
    } catch (e) {
        toast('Failed to import URL', 'error');
    }
});

$('#urlInput').addEventListener('keypress', (e) => {
    if (e.key === 'Enter') $('#urlModalSubmit').click();
});

// === Chat ===

const chatInput = $('#chatInput');
const sendBtn = $('#sendBtn');
const chatMessages = $('#chatMessages');

chatInput.addEventListener('input', () => {
    sendBtn.disabled = !chatInput.value.trim();
    // Auto-resize
    chatInput.style.height = 'auto';
    chatInput.style.height = Math.min(chatInput.scrollHeight, 120) + 'px';
});

chatInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        if (!sendBtn.disabled) sendQuestion();
    }
});

sendBtn.addEventListener('click', sendQuestion);

// Example questions
$$('.example-chip').forEach(chip => {
    chip.addEventListener('click', () => {
        chatInput.value = chip.dataset.q;
        chatInput.dispatchEvent(new Event('input'));
        sendQuestion();
    });
});

async function sendQuestion() {
    const question = chatInput.value.trim();
    if (!question) return;

    // Clear welcome screen
    const welcome = $('.chat-welcome');
    if (welcome) welcome.remove();

    // Render user message
    addMessage('user', 'You', question);

    // Clear input
    chatInput.value = '';
    chatInput.style.height = 'auto';
    sendBtn.disabled = true;

    // Show typing indicator
    const typingEl = addMessage('ai', llmConfigured ? 'AI' : '检索模式', '', true, [], llmConfigured);

    try {
        const res = await fetch(`${API}/chat/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                question: question,
                document_id: selectedDocId
            })
        });

        const data = await res.json();

        // Remove typing indicator
        typingEl.remove();

        // Render AI answer
        addMessage('ai', 'AI', data.answer, false, data.citations, data.has_llm);

    } catch (e) {
        typingEl.remove();
        addMessage('ai', 'AI', 'Sorry, an error occurred while processing your question. Please try again.');
        toast('Request failed', 'error');
    }
}

function addMessage(role, name, content, isTyping = false, citations = [], hasLLM = true) {
    const msg = document.createElement('div');
    msg.className = `message ${role}`;

    const avatarText = role === 'user' ? 'U' : 'AI';
    msg.innerHTML = `
        <div class="message-avatar">${avatarText}</div>
        <div class="message-content">
            <div class="message-name">${name}</div>
            <div class="message-body"></div>
        </div>
    `;

    const body = msg.querySelector('.message-body');

    if (isTyping) {
        const label = hasLLM ? '' : '<span class="typing-label">检索中...</span>';
        body.innerHTML = '<div class="typing-indicator">' + label + '<span></span><span></span><span></span></div>';
    } else {
        // Format answer text
        body.innerHTML = formatAnswer(content);

        // Add citations
        if (citations && citations.length > 0) {
            const citeSection = document.createElement('div');
            citeSection.className = 'citations-section';
            citeSection.innerHTML = `
                <div class="citations-title">Sources (${citations.length})</div>
            `;
            citations.forEach((cite, i) => {
                const card = document.createElement('div');
                card.className = 'citation-card';

                const headerParts = [];
                headerParts.push(`<span class="citation-source">Source ${i + 1}</span>`);
                if (cite.page) headerParts.push(`<span class="citation-page">Page ${cite.page}</span>`);
                if (cite.section) headerParts.push(`<span class="citation-section">Section ${cite.section}</span>`);
                if (cite.score) headerParts.push(`<span class="citation-score">${Math.round(cite.score * 100)}% match</span>`);

                card.innerHTML = `
                    <div class="citation-header">${headerParts.join('')}</div>
                    <div class="citation-text">${escapeHtml(cite.text)}</div>
                `;

                card.addEventListener('click', () => {
                    card.querySelector('.citation-text').classList.toggle('expanded');
                });

                citeSection.appendChild(card);
            });
            body.appendChild(citeSection);
        }

        if (!hasLLM) {
            const note = document.createElement('p');
            note.style.cssText = 'font-size: 12px; color: var(--text-muted); margin-top: 8px; padding-top: 8px; border-top: 1px solid var(--border);';
            note.textContent = 'Note: LLM not configured. Showing retrieved passages. Set LLM_API_KEY for AI-generated answers.';
            body.appendChild(note);
        }
    }

    chatMessages.appendChild(msg);
    chatMessages.scrollTop = chatMessages.scrollHeight;
    return msg;
}

function formatAnswer(text) {
    // Basic markdown-like formatting
    let html = escapeHtml(text);

    // Code blocks
    html = html.replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>');

    // Bold
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');

    // Inline code
    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Paragraphs
    html = html.split('\n\n').map(p => `<p>${p.replace(/\n/g, '<br>')}</p>`).join('');

    return html;
}

// === Search ===

const searchInput = $('#searchInput');
const searchBtn = $('#searchBtn');
const searchResults = $('#searchResults');

searchBtn.addEventListener('click', doSearch);
searchInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') doSearch();
});

async function doSearch() {
    const query = searchInput.value.trim();
    if (!query) return;

    searchResults.innerHTML = '<div class="search-empty">Searching...</div>';

    try {
        const res = await fetch(`${API}/chat/search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                document_id: selectedDocId
            })
        });
        const data = await res.json();

        if (data.results.length === 0) {
            searchResults.innerHTML = '<div class="search-empty">No results found. Try a different query.</div>';
            return;
        }

        searchResults.innerHTML = '';
        data.results.forEach(result => {
            const card = document.createElement('div');
            card.className = 'search-result-card';

            const metaTags = [];
            if (result.page) metaTags.push(`<span class="tag">Page ${result.page}</span>`);
            if (result.section) metaTags.push(`<span class="tag">Section ${result.section}</span>`);

            card.innerHTML = `
                <div class="search-result-header">
                    <span class="search-result-name">${escapeHtml(result.document_name)}</span>
                    ${metaTags.join('')}
                    <span class="search-result-score">${Math.round(result.score * 100)}% match</span>
                </div>
                <div class="search-result-text">${escapeHtml(result.text)}</div>
            `;

            searchResults.appendChild(card);
        });
    } catch (e) {
        searchResults.innerHTML = '<div class="search-empty">Search failed. Please try again.</div>';
    }
}

// === Keyword Locator ===

const keywordInput = $('#keywordInput');
const keywordBtn = $('#keywordBtn');
const keywordResults = $('#keywordResults');

keywordBtn.addEventListener('click', doKeywordSearch);
keywordInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') doKeywordSearch();
});

// Convert snippet sentinel markers (\u0001 ... \u0002) into <mark> highlights.
function renderSnippet(snippet) {
    let html = escapeHtml(snippet);
    html = html.replace(/\u0001/g, '<mark class="kw-hit">').replace(/\u0002/g, '</mark>');
    return html;
}

async function doKeywordSearch() {
    const query = keywordInput.value.trim();
    if (!query) return;

    keywordResults.innerHTML = '<div class="search-empty">Locating occurrences...</div>';

    try {
        const res = await fetch(`${API}/chat/keyword`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query: query,
                document_id: selectedDocId,
                case_sensitive: $('#kwCaseSensitive').checked,
                whole_word: $('#kwWholeWord').checked,
            })
        });
        const data = await res.json();

        if (!data.hits || data.hits.length === 0) {
            keywordResults.innerHTML = `<div class="search-empty">No occurrences of "<b>${escapeHtml(query)}</b>" found.</div>`;
            return;
        }

        const summary = document.createElement('div');
        summary.className = 'keyword-summary';
        summary.innerHTML = `Found <b>${data.total_matches}</b> occurrence(s) of ` +
            `"<b>${escapeHtml(query)}</b>" across <b>${data.documents_searched}</b> document(s). ` +
            `Showing ${data.hits.length}.`;
        keywordResults.innerHTML = '';
        keywordResults.appendChild(summary);

        // Group hits by document for a clean layout
        const byDoc = {};
        data.hits.forEach(h => {
            (byDoc[h.document_name] = byDoc[h.document_name] || []).push(h);
        });

        Object.keys(byDoc).forEach(docName => {
            const group = document.createElement('div');
            group.className = 'keyword-group';
            const heading = document.createElement('div');
            heading.className = 'keyword-group-title';
            heading.textContent = docName;
            group.appendChild(heading);

            byDoc[docName].forEach(h => {
                const card = document.createElement('div');
                card.className = 'keyword-hit-card';
                const meta = [];
                if (h.page) meta.push(`<span class="tag">Page ${h.page}</span>`);
                meta.push(`<span class="tag">#${h.occurrence}</span>`);
                card.innerHTML = `
                    <div class="keyword-hit-header">${meta.join('')}</div>
                    <div class="keyword-hit-snippet">${renderSnippet(h.snippet)}</div>
                `;
                group.appendChild(card);
            });
            keywordResults.appendChild(group);
        });
    } catch (e) {
        keywordResults.innerHTML = '<div class="search-empty">Keyword search failed. Please try again.</div>';
    }
}

// === Summary ===

async function loadSummary(docId) {
    const content = $('#summaryContent');
    content.innerHTML = '<div class="summary-empty">Generating summary...</div>';

    try {
        const res = await fetch(`${API}/documents/${docId}/summary`);
        const data = await res.json();

        let html = `<div class="summary-body">${escapeHtml(data.summary).replace(/\n/g, '<br>')}</div>`;

        if (data.key_points && data.key_points.length > 0) {
            html += '<div class="summary-key-points"><h4>Key Points</h4><ul>';
            data.key_points.forEach(point => {
                html += `<li>${escapeHtml(point)}</li>`;
            });
            html += '</ul></div>';
        }

        if (!data.has_llm) {
            html += '<p style="font-size:12px;color:var(--text-muted);margin-top:12px;padding-top:12px;border-top:1px solid var(--border);">Extractive summary (LLM not configured). Set LLM_API_KEY for AI-powered summaries.</p>';
        }

        content.innerHTML = html;
    } catch (e) {
        content.innerHTML = '<div class="summary-empty">Failed to generate summary.</div>';
    }
}

// === LLM Status ===

async function updateLLMStatus() {
    const el = $('#llmStatus');
    try {
        const res = await fetch(`${API}/documents/health`);
        const data = await res.json();
        llmConfigured = !!data.llm_configured;

        if (data.llm_configured) {
            el.innerHTML = '<span class="status-dot online"></span><span class="status-text">LLM: ' + escapeHtml(data.llm_model || 'Configured') + '</span>';
        } else {
            el.innerHTML = '<span class="status-dot offline"></span><span class="status-text">LLM not configured (fallback mode)</span>';
        }
    } catch (e) {
        el.innerHTML = '<span class="status-dot offline"></span><span class="status-text">Server offline</span>';
    }
}

// === Init ===

loadDocuments();
setInterval(updateLLMStatus, 30000);
