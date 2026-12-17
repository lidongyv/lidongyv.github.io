/* Lidong Yu — site behaviour. No dependencies. */
(function () {
  'use strict';

  var doc = document;
  var root = doc.documentElement;
  // <html> is the root; its parentNode is the document and has no classList
  root.classList.remove('no-js');

  /* ---------- Theme ---------- */
  var THEME_KEY = 'ldy-theme';
  function applyTheme(t) {
    if (t === 'light' || t === 'dark') { root.setAttribute('data-theme', t); }
    else { root.removeAttribute('data-theme'); }
    var m = doc.querySelector('meta[name="theme-color"]');
    if (m) {
      var dark = t === 'dark' || (!t && window.matchMedia('(prefers-color-scheme: dark)').matches);
      m.setAttribute('content', dark ? '#08090c' : '#ffffff');
    }
  }
  try { applyTheme(localStorage.getItem(THEME_KEY)); } catch (e) { applyTheme(null); }

  function syncThemeBtn() {
    var btn = doc.querySelector('[data-theme-toggle]');
    if (!btn) return;
    var isDark = root.getAttribute('data-theme') === 'dark' ||
      (!root.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
    btn.setAttribute('aria-pressed', isDark ? 'true' : 'false');
    btn.setAttribute('aria-label', isDark ? (btn.dataset.labelLight || 'Switch to light theme')
                                          : (btn.dataset.labelDark || 'Switch to dark theme'));
    btn.title = btn.getAttribute('aria-label');
  }
  applyTheme(root.getAttribute('data-theme'));
  syncThemeBtn();

  doc.addEventListener('click', function (e) {
    var t = e.target.closest && e.target.closest('[data-theme-toggle]');
    if (t) {
      var isDark = root.getAttribute('data-theme') === 'dark' ||
        (!root.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
      var next = isDark ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem(THEME_KEY, next); } catch (err) {}
      syncThemeBtn();
      return;
    }
    var langBtn = e.target.closest && e.target.closest('[data-lang-toggle]');
    if (langBtn) {
      var alt = root.getAttribute('data-alt');
      if (alt) window.location.href = alt;
    }
  });

  /* ---------- Mobile nav ---------- */
  var toggle = doc.querySelector('.nav-toggle');
  var nav = doc.getElementById('site-nav');
  if (toggle && nav) {
    toggle.addEventListener('click', function () {
      var open = nav.classList.toggle('is-open');
      toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      doc.body.classList.toggle('nav-open', open);
    });
    nav.addEventListener('click', function (e) {
      if (e.target.tagName === 'A') {
        nav.classList.remove('is-open');
        toggle.setAttribute('aria-expanded', 'false');
        doc.body.classList.remove('nav-open');
      }
    });
    doc.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && nav.classList.contains('is-open')) {
        nav.classList.remove('is-open');
        toggle.setAttribute('aria-expanded', 'false');
        doc.body.classList.remove('nav-open');
      }
    });
  }

  /* ---------- Sticky header + back to top ---------- */
  var header = doc.querySelector('.site-header');
  var toTop = doc.querySelector('.to-top');
  var raf = false;
  function onScroll() {
    var y = window.scrollY || doc.documentElement.scrollTop;
    if (header) header.classList.toggle('is-stuck', y > 8);
    if (toTop) toTop.classList.toggle('is-visible', y > 700);
    var bar = doc.querySelector('.reading-bar');
    if (bar) {
      var h = doc.documentElement.scrollHeight - window.innerHeight;
      bar.style.width = (h > 0 ? Math.min(100, (y / h) * 100) : 0) + '%';
    }
    raf = false;
  }
  window.addEventListener('scroll', function () {
    if (!raf) { raf = true; window.requestAnimationFrame(onScroll); }
  }, { passive: true });
  onScroll();
  if (toTop) toTop.addEventListener('click', function () {
    window.scrollTo({ top: 0, behavior: 'smooth' });
  });

  /* ---------- Scroll reveal ---------- */
  var reveals = doc.querySelectorAll('[data-reveal]');
  if ('IntersectionObserver' in window && reveals.length) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) { en.target.classList.add('is-in'); io.unobserve(en.target); }
      });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.04 });
    reveals.forEach(function (el) { io.observe(el); });
  } else {
    reveals.forEach(function (el) { el.classList.add('is-in'); });
  }

  /* ---------- Repo filters ---------- */
  var filters = doc.querySelectorAll('.chip[data-filter]');
  if (filters.length) {
    filters.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var want = btn.getAttribute('data-filter');
        filters.forEach(function (b) {
          b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
        });
        doc.querySelectorAll('.repo[data-kind]').forEach(function (card) {
          var kinds = (card.getAttribute('data-kind') || '').split(/\s+/);
          var show = want === 'all' || kinds.indexOf(want) !== -1;
          card.hidden = !show;
        });
        doc.querySelectorAll('[data-group]').forEach(function (group) {
          var kids = group.querySelectorAll('.repo[data-kind]');
          var visible = 0;
          kids.forEach(function (k) { if (!k.hidden) visible++; });
          group.hidden = visible === 0;
        });
      });
    });
  }

  /* ---------- Copy to clipboard ---------- */
  var toast = doc.querySelector('.toast');
  var toastTimer = null;
  doc.addEventListener('click', function (e) {
    var btn = e.target.closest && e.target.closest('[data-copy]');
    if (!btn) return;
    var text = btn.getAttribute('data-copy');
    function done(ok) {
      if (!toast) return;
      toast.textContent = ok ? (toast.dataset.copied || 'Copied') : (toast.dataset.failed || 'Copy failed');
      toast.classList.add('is-on');
      clearTimeout(toastTimer);
      toastTimer = setTimeout(function () { toast.classList.remove('is-on'); }, 1800);
    }
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(function () { done(true); }, function () { done(false); });
    } else {
      try {
        var ta = doc.createElement('textarea');
        ta.value = text; ta.setAttribute('readonly', ''); ta.style.position = 'fixed'; ta.style.opacity = '0';
        doc.body.appendChild(ta); ta.select(); doc.execCommand('copy'); doc.body.removeChild(ta);
        done(true);
      } catch (err) { done(false); }
    }
  });

  /* ---------- Blog search + tag filter ---------- */
  var searchInput = doc.getElementById('blog-search');
  var searchClear = doc.getElementById('blog-search-clear');
  var countEl = doc.getElementById('blog-count');
  var emptyEl = doc.getElementById('blog-empty');
  var tagChips = Array.prototype.slice.call(doc.querySelectorAll('[data-tag-filter]'));
  var postItems = Array.prototype.slice.call(doc.querySelectorAll('.post-item[data-search]'));
  var privateChip = doc.querySelector('[data-private-tag]');
  var privateLabel = privateChip ? (privateChip.getAttribute('data-private-tag') || '') : '';
  var privateGate = doc.getElementById('private-gate');
  var privatePayloadEl = doc.getElementById('private-posts-payload');
  var privateUnlocked = false;

  if (postItems.length || privateChip) {
    var total = postItems.length;
    var state = { q: '', tag: '' };

    function readUrl() {
      try {
        var p = new URLSearchParams(window.location.search);
        state.q = (p.get('q') || '').trim();
        state.tag = (p.get('tag') || '').trim();
      } catch (e) { /* very old browser */ }
    }
    function writeUrl() {
      try {
        var p = new URLSearchParams(window.location.search);
        if (state.q) { p.set('q', state.q); } else { p.delete('q'); }
        if (state.tag) { p.set('tag', state.tag); } else { p.delete('tag'); }
        var qs = p.toString();
        history.replaceState(null, '', window.location.pathname + (qs ? '?' + qs : ''));
      } catch (e) { /* ignore */ }
    }
    function apply(scroll) {
      var q = state.q.toLowerCase();
      var shown = 0;
      postItems.forEach(function (item) {
        var hay = item.getAttribute('data-search') || '';
        var tags = (item.getAttribute('data-tags') || '').split('|');
        var okQ = !q || hay.indexOf(q) !== -1;
        var okT = !state.tag || tags.indexOf(state.tag) !== -1;
        var show = okQ && okT;
        item.hidden = !show;
        if (show) { shown++; }
      });
      tagChips.forEach(function (c) {
        c.setAttribute('aria-pressed', (c.getAttribute('data-tag-filter') || '') === state.tag ? 'true' : 'false');
      });
      if (privateChip) {
        privateChip.setAttribute('aria-pressed', (privateUnlocked && state.tag === privateLabel) ? 'true' : 'false');
      }
      if (searchInput && searchInput.value !== state.q) { searchInput.value = state.q; }
      if (searchClear) { searchClear.hidden = !state.q; }
      if (countEl) {
        countEl.textContent = shown === total
          ? ''
          : (countEl.getAttribute('data-tpl') || '%s / %s').replace('%s', shown).replace('%s', total);
      }
      if (emptyEl) { emptyEl.hidden = shown !== 0; }
      if (scroll) {
        var list = doc.querySelector('.tag-filters');
        if (list) { window.scrollTo({ top: list.getBoundingClientRect().top + window.scrollY - 80, behavior: 'smooth' }); }
      }
    }

    if (countEl) {
      countEl.setAttribute('data-tpl',
        doc.documentElement.lang === 'en' ? '%s of %s entries' : '显示 %s / %s 条');
    }
    if (searchInput) {
      var t = null;
      searchInput.addEventListener('input', function () {
        clearTimeout(t);
        t = setTimeout(function () {
          state.q = searchInput.value.trim();
          apply(false);
          writeUrl();
        }, 120);
      });
      searchInput.addEventListener('keydown', function (e) {
        if (e.key === 'Escape') { searchInput.value = ''; state.q = ''; apply(false); writeUrl(); }
      });
    }
    if (searchClear) {
      searchClear.addEventListener('click', function () {
        if (searchInput) { searchInput.value = ''; searchInput.focus(); }
        state.q = ''; apply(false); writeUrl();
      });
    }
    tagChips.forEach(function (chip) {
      chip.addEventListener('click', function () {
        var v = chip.getAttribute('data-tag-filter') || '';
        state.tag = (state.tag === v) ? '' : v;
        apply(true);
        writeUrl();
      });
    });
    function bindTagLink(a) {
      a.addEventListener('click', function (e) {
        e.preventDefault();
        state.tag = a.getAttribute('data-tag') || '';
        apply(true);
        writeUrl();
      });
    }
    doc.querySelectorAll('.tag--link').forEach(bindTagLink);

    function setGateError(message) {
      var err = doc.getElementById('private-gate-error');
      if (!err) return;
      err.textContent = message || '';
      err.hidden = !message;
    }
    function closeGate() {
      if (!privateGate) return;
      if (typeof privateGate.close === 'function' && privateGate.open) {
        try { privateGate.close(); } catch (e) { privateGate.removeAttribute('open'); }
      } else {
        privateGate.removeAttribute('open');
      }
    }
    function openGate() {
      if (!privateGate) return;
      setGateError('');
      var input = doc.getElementById('private-gate-input');
      if (input) input.value = '';
      if (privateGate.open) return;
      if (typeof privateGate.showModal === 'function') {
        try { privateGate.showModal(); } catch (e) { privateGate.setAttribute('open', ''); }
      } else {
        privateGate.setAttribute('open', '');
      }
      if (input) window.setTimeout(function () { input.focus(); }, 30);
    }
    function bytesFromBase64(value) {
      var binary = window.atob(value);
      var bytes = new Uint8Array(binary.length);
      for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return bytes;
    }
    function decryptPrivate(password, payload) {
      if (!window.crypto || !window.crypto.subtle || !window.TextDecoder) {
        return Promise.reject(new Error('unsupported'));
      }
      var encoder = new TextEncoder();
      return window.crypto.subtle.importKey(
        'raw', encoder.encode(password), 'PBKDF2', false, ['deriveKey']
      ).then(function (keyMaterial) {
        return window.crypto.subtle.deriveKey(
          { name: 'PBKDF2', salt: bytesFromBase64(payload.salt), iterations: payload.iter, hash: 'SHA-256' },
          keyMaterial,
          { name: 'AES-GCM', length: 256 },
          false,
          ['decrypt']
        );
      }).then(function (key) {
        return window.crypto.subtle.decrypt(
          { name: 'AES-GCM', iv: bytesFromBase64(payload.iv) },
          key,
          bytesFromBase64(payload.ct)
        );
      }).then(function (plain) {
        return new TextDecoder().decode(plain);
      });
    }
    function bumpPrivateCounts(added) {
      if (!added.length) return;
      var increments = {};
      added.forEach(function (item) {
        (item.getAttribute('data-tags') || '').split('|').forEach(function (t) {
          if (t) increments[t] = (increments[t] || 0) + 1;
        });
      });
      tagChips.forEach(function (chip) {
        var v = chip.getAttribute('data-tag-filter') || '';
        var count = chip.querySelector('.count');
        if (!count) return;
        var n = v === '' ? added.length : (increments[v] || 0);
        if (n) count.textContent = String((parseInt(count.textContent, 10) || 0) + n);
      });
      if (privateChip) {
        var privateCount = privateChip.querySelector('[data-private-count]');
        if (privateCount) {
          privateCount.textContent = String(added.length);
          privateCount.hidden = false;
        }
      }
    }
    function injectPrivate(payload) {
      var list = doc.querySelector('.post-list');
      if (!payload || !list) return;
      list.insertAdjacentHTML('beforeend', payload);
      var added = Array.prototype.slice.call(list.querySelectorAll('.post-item[data-private="1"]'));
      bumpPrivateCounts(added);
      added.forEach(function (item) {
        item.querySelectorAll('.tag--link').forEach(bindTagLink);
      });
      postItems = Array.prototype.slice.call(doc.querySelectorAll('.post-item[data-search]'));
      total = postItems.length;
    }
    if (privateChip) {
      privateChip.addEventListener('click', function () {
        if (!privateUnlocked) { openGate(); return; }
        state.tag = state.tag === privateLabel ? '' : privateLabel;
        apply(true);
        writeUrl();
      });
    }
    if (privateGate) {
      privateGate.addEventListener('click', function (e) {
        if (e.target === privateGate) closeGate();
      });
      doc.querySelectorAll('[data-private-close]').forEach(function (btn) {
        btn.addEventListener('click', closeGate);
      });
      var gateForm = doc.getElementById('private-gate-form');
      if (gateForm) {
        gateForm.addEventListener('submit', function (e) {
          e.preventDefault();
          var input = doc.getElementById('private-gate-input');
          var password = input ? input.value : '';
          var submitBtn = gateForm.querySelector('button[type="submit"]');
          if (!password) {
            var errEl = doc.getElementById('private-gate-error');
            setGateError(errEl ? (errEl.getAttribute('data-wrong') || '') : '');
            if (input) input.focus();
            return;
          }
          if (submitBtn) submitBtn.disabled = true;
          setGateError('');
          var payload;
          try {
            payload = JSON.parse(privatePayloadEl ? privatePayloadEl.textContent : '');
          } catch (err) {
            setGateError('Private payload is unavailable.');
            if (submitBtn) submitBtn.disabled = false;
            return;
          }
          decryptPrivate(password, payload).then(function (html) {
            privateUnlocked = true;
            injectPrivate(html);
            state.tag = privateLabel;
            closeGate();
            apply(false);
            writeUrl();
          }).catch(function () {
            var err = doc.getElementById('private-gate-error');
            setGateError((err && err.getAttribute('data-wrong')) || 'Incorrect password.');
            if (input) { input.select(); input.focus(); }
          }).then(function () {
            if (submitBtn) submitBtn.disabled = false;
          });
        });
      }
    }

    readUrl();
    apply(false);
    if (privateChip && state.tag === privateLabel) openGate();
  }

  /* ---------- Year ---------- */
  doc.querySelectorAll('[data-year]').forEach(function (el) {
    el.textContent = String(new Date().getFullYear());
  });
})();
