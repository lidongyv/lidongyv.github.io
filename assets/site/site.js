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

  if (postItems.length) {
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
    doc.querySelectorAll('.tag--link').forEach(function (a) {
      a.addEventListener('click', function (e) {
        e.preventDefault();
        state.tag = a.getAttribute('data-tag') || '';
        apply(true);
        writeUrl();
      });
    });

    readUrl();
    apply(false);
  }

  /* ---------- Dedicated private blog page ---------- */
  var privateForm = doc.getElementById('private-blog-form');
  var privatePayloadEl = doc.getElementById('private-posts-payload');
  if (privateForm && privatePayloadEl) {
    var privateGate = doc.getElementById('private-blog-gate');
    var privateList = doc.getElementById('private-blog-list');
    var privateInput = doc.getElementById('private-blog-input');
    var privateError = doc.getElementById('private-blog-error');
    var privateSubmit = privateForm.querySelector('button[type="submit"]');

    function setPrivateError(message) {
      if (!privateError) return;
      privateError.textContent = message || '';
      privateError.hidden = !message;
    }
    function decodePrivateBytes(value) {
      var binary = window.atob(value);
      var bytes = new Uint8Array(binary.length);
      for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return bytes;
    }
    function decryptPrivateText(password, payload) {
      if (!window.crypto || !window.crypto.subtle || !window.TextDecoder) {
        return Promise.reject(new Error('unsupported'));
      }
      var encoder = new TextEncoder();
      return window.crypto.subtle.importKey(
        'raw', encoder.encode(password), 'PBKDF2', false, ['deriveKey']
      ).then(function (keyMaterial) {
        return window.crypto.subtle.deriveKey(
          { name: 'PBKDF2', salt: decodePrivateBytes(payload.salt), iterations: payload.iter, hash: 'SHA-256' },
          keyMaterial,
          { name: 'AES-GCM', length: 256 },
          false,
          ['decrypt']
        );
      }).then(function (key) {
        return window.crypto.subtle.decrypt(
          { name: 'AES-GCM', iv: decodePrivateBytes(payload.iv) },
          key,
          decodePrivateBytes(payload.ct)
        );
      }).then(function (plain) {
        return new TextDecoder().decode(plain);
      });
    }

    privateForm.addEventListener('submit', function (e) {
      e.preventDefault();
      var password = privateInput ? privateInput.value : '';
      if (!password) {
        setPrivateError((privateError && privateError.getAttribute('data-wrong')) || '');
        if (privateInput) privateInput.focus();
        return;
      }
      if (privateSubmit) privateSubmit.disabled = true;
      setPrivateError('');
      var payload;
      try {
        payload = JSON.parse(privatePayloadEl.textContent || '');
      } catch (err) {
        setPrivateError(doc.documentElement.lang === 'en'
          ? 'Could not unlock. Please refresh and try again.'
          : '解锁失败，请刷新后重试。');
        if (privateSubmit) privateSubmit.disabled = false;
        return;
      }
      decryptPrivateText(password, payload).then(function (html) {
        if (privateGate) privateGate.hidden = true;
        if (privateList) {
          privateList.innerHTML = html;
          privateList.hidden = false;
        }
        if (privateInput) privateInput.value = '';
      }).catch(function () {
        setPrivateError((privateError && privateError.getAttribute('data-wrong')) || 'Incorrect password.');
        if (privateInput) { privateInput.select(); privateInput.focus(); }
      }).then(function () {
        if (privateSubmit) privateSubmit.disabled = false;
      });
    });
  }

  /* ---------- Year ---------- */
  doc.querySelectorAll('[data-year]').forEach(function (el) {
    el.textContent = String(new Date().getFullYear());
  });

  /* ---------- Post TOC: heading anchors + scroll-spy (2026-12) ---------- */
  var prose = doc.querySelector('.post-main .prose');
  if (prose) {
    prose.querySelectorAll('h2[id], h3[id]').forEach(function (h) {
      var a = doc.createElement('a');
      a.className = 'heading-anchor';
      a.href = '#' + h.id;
      a.setAttribute('aria-label', '本节链接');
      a.textContent = '#';
      h.appendChild(a);
    });
  }
  var tocSide = doc.querySelector('.toc-side');
  if (tocSide) {
    var tocLinks = Array.prototype.slice.call(tocSide.querySelectorAll('a[href^="#"]'));
    var tocTargets = tocLinks.map(function (a) {
      return doc.getElementById(a.getAttribute('href').slice(1));
    }).filter(Boolean);
    var spyQueued = false;
    var updateSpy = function () {
      spyQueued = false;
      var y = window.scrollY + 124;
      var cur = null;
      for (var i = 0; i < tocTargets.length; i++) {
        if (tocTargets[i].getBoundingClientRect().top + window.scrollY <= y) cur = tocTargets[i];
        else break;
      }
      if (!cur) cur = tocTargets[0];
      if (!cur) return;
      tocLinks.forEach(function (a) {
        a.classList.toggle('is-active', a.getAttribute('href') === '#' + cur.id);
      });
    };
    window.addEventListener('scroll', function () {
      if (!spyQueued) { spyQueued = true; window.requestAnimationFrame(updateSpy); }
    }, { passive: true });
    updateSpy();
  }
  doc.querySelectorAll('.toc-mobile a[href^="#"]').forEach(function (a) {
    a.addEventListener('click', function () {
      var box = a.closest('details');
      if (box) box.open = false;
    });
  });

})();
