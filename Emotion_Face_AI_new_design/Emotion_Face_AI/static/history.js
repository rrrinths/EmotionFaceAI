/* Локальная история анализов (хранится только в браузере пользователя) */
(function () {
    var KEY = 'efa_history_v1';
    var MODES = { voice: '🎙 Голос', face: '🎭 Лицо', camera: '📷 Камера' };
    function load() { try { return JSON.parse(localStorage.getItem(KEY) || '[]'); } catch (e) { return []; } }
    function store(h) { try { localStorage.setItem(KEY, JSON.stringify(h)); } catch (e) {} }

    var meta = document.getElementById('resultData');
    if (meta) {
        try {
            var d = JSON.parse(meta.textContent);
            d.t = Date.now();
            var h = load(), last = h[0];
            var dup = last && last.mode === d.mode && last.label === d.label && last.score === d.score && (d.t - last.t) < 10000;
            if (!dup) { h.unshift(d); store(h.slice(0, 20)); }
        } catch (e) {}
    }

    var list = document.getElementById('historyList');
    if (!list) return;
    function fmt(t) {
        var dt = new Date(t), now = new Date();
        var time = dt.toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' });
        return dt.toDateString() === now.toDateString() ? time : dt.toLocaleDateString('ru-RU', { day: 'numeric', month: 'short' }) + ', ' + time;
    }
    function render() {
        var items = load().slice(0, 6);
        list.textContent = '';
        if (!items.length) {
            var e = document.createElement('div'); e.className = 'hist-empty';
            e.textContent = 'Пока пусто. Результаты появятся здесь.'; list.appendChild(e); return;
        }
        items.forEach(function (it) {
            var row = document.createElement('div'); row.className = 'hist-item';
            var a = document.createElement('span');
            a.textContent = (it.emoji || '') + ' ' + (it.label || '') + (it.score != null ? ' · ' + Math.round(it.score) + '%' : '') + ' — ' + (MODES[it.mode] || '');
            var b = document.createElement('span'); b.textContent = fmt(it.t);
            row.appendChild(a); row.appendChild(b); list.appendChild(row);
        });
        var c = document.createElement('button'); c.type = 'button'; c.className = 'hist-clear'; c.textContent = 'Очистить историю';
        c.onclick = function () { store([]); render(); };
        list.appendChild(c);
    }
    render();
})();
