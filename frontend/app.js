(() => {
  "use strict";
  const I18N = window.PD_I18N;
  const LANG_KEY = "panta_doctor_lang";
  let currentLang = "te";
  let selectedFile = null;
  let lastPredictData = null;
  let lastWeatherData = null;
  let lastSpeakText = "";
  let currentVoice = null;
  let localAudio;
  function stopAudio() {
    localAudio?.pause();
    window.speechSynthesis?.cancel();
  }
  let abortController = null;

  const $ = (id) => document.getElementById(id);
  const views = { home:$("view-home"), preview:$("view-preview"), loading:$("view-loading"), result:$("view-result") };

  function t(key, vars) {
    const dict = I18N[currentLang] || I18N.te;
    let str = dict[key];
    if (typeof str !== "string") str = (I18N.te && I18N.te[key]) || key;
    if (vars) Object.keys(vars).forEach(k => str = str.replace(new RegExp("\\{"+k+"\\}","g"), String(vars[k])));
    return str;
  }
  function showView(name) {
    stopAudio();
    Object.keys(views).forEach(k => views[k].classList.toggle("hidden", k !== name));
    window.scrollTo({ top:0, behavior:"smooth" });
  }
  function applyStaticTranslations() {
    document.documentElement.lang = currentLang;
    document.title = t("appTitle");
    document.querySelectorAll("[data-i18n]").forEach(el => el.textContent = t(el.dataset.i18n));
    document.querySelectorAll("[data-i18n-placeholder]").forEach(el => el.placeholder = t(el.dataset.i18nPlaceholder));
    $("btnChooseTe").textContent = I18N.languages.te;
    $("btnChooseEn").textContent = I18N.languages.en;
    $("btnLangTe").textContent = I18N.languages.te;
    $("btnLangEn").textContent = I18N.languages.en;
    $("btnLangTe").classList.toggle("active", currentLang === "te");
    $("btnLangEn").classList.toggle("active", currentLang === "en");
    $("weatherAttribution").textContent = t("attributionPrefix") + "Open-Meteo.com";
    updateMicVisibility();
  }
  function setLanguage(lang, opts={save:true}) {
    if (lang !== "te" && lang !== "en") lang = "te";
    stopAudio();
    currentLang = lang;
    applyStaticTranslations();
    if (opts.save) { try { localStorage.setItem(LANG_KEY, lang); } catch(_) {} }
    if (lastPredictData) {
      const selected = $("modelGuidance").querySelector(".leaf-guide[open]")?.dataset.key;
      renderResult(lastPredictData);
      if (selected) $("modelGuidance").querySelectorAll(".leaf-guide").forEach(card => {
        card.open = card.dataset.key === selected;
        if (card.open && card.closest(".guide-library")) card.closest(".guide-library").open = true;
      });
    }
    if (lastWeatherData) renderWeather(lastWeatherData);
    refreshVoices(); updateVoiceUI();
  }
  function getSavedLang() {
    try { const v = localStorage.getItem(LANG_KEY); return (v === "en" || v === "te") ? v : null; } catch(_) { return null; }
  }

  function onFilePicked(ev) {
    const file = ev.target.files && ev.target.files[0];
    if (!file) return;
    if (!file.type || !file.type.startsWith("image/")) { alert(t("chooseFileError")); return; }
    if (file.size > 15*1024*1024) { alert(t("fileTooLarge")); return; }
    selectedFile = file;
    lastPredictData = null;
    const thumb = $("scannedLeaf");
    if (thumb.src) URL.revokeObjectURL(thumb.src);
    thumb.src = URL.createObjectURL(file);
    const url = URL.createObjectURL(file);
    const img = $("previewImg");
    img.onload = () => URL.revokeObjectURL(url);
    img.src = url;
    showView("preview");
  }
  $("btnCamera").addEventListener("click", () => { $("cameraInput").value=""; $("cameraInput").click(); });
  $("btnGallery").addEventListener("click", () => { $("galleryInput").value=""; $("galleryInput").click(); });
  $("cameraInput").addEventListener("change", onFilePicked);
  $("galleryInput").addEventListener("change", onFilePicked);
  const dropZone = $("dropZone");
  ["dragenter","dragover"].forEach(type => dropZone.addEventListener(type, ev => {
    ev.preventDefault(); dropZone.classList.add("dragging");
  }));
  ["dragleave","drop"].forEach(type => dropZone.addEventListener(type, ev => {
    ev.preventDefault(); dropZone.classList.remove("dragging");
  }));
  dropZone.addEventListener("drop", ev => {
    if (ev.dataTransfer.files.length) onFilePicked({target:{files:ev.dataTransfer.files}});
  });
  function navigatePanel(id, button) {
    showView("home");
    document.querySelectorAll(".nav-link").forEach(el => el.classList.toggle("active",el === button));
    requestAnimationFrame(() => {
      if (id === "scanPanel") window.scrollTo({top:0,behavior:"smooth"});
      else $(id).scrollIntoView({behavior:"smooth",block:"start"});
    });
  }
  [["navScan","scanPanel"],["navWeather","weatherPanel"],["navGuide","guidePanel"]].forEach(([button,id]) =>
    $(button).addEventListener("click", () => navigatePanel(id,$(button))));

  $("btnRetake").addEventListener("click", () => { selectedFile=null; showView("home"); });
  $("btnUsePhoto").addEventListener("click", () => { if (selectedFile) runPredict(); });

  async function runPredict() {
    if (!selectedFile) return;
    showView("loading");
    $("loadingSpinner").classList.remove("hidden");
    $("loadingTitle").textContent = t("checking");
    $("loadingMsg").textContent = t("pleaseWait");
    $("networkRetryBox").classList.add("hidden");
    if (abortController) abortController.abort();
    abortController = new AbortController();
    const timer = setTimeout(() => abortController.abort(), 25000);
    try {
      const fd = new FormData();
      fd.append("file", selectedFile);
      fd.append("crop", "rice");
      if ($("experimentalMode").checked) fd.append("experimental", "true");
      const res = await fetch("/predict", { method:"POST", body:fd, signal:abortController.signal });
      clearTimeout(timer);
      const data = await res.json().catch(() => null);
      if (!data || (!res.ok && data.status !== "error")) { showNetworkError(t("serverError")); return; }
      if (data.status === "error") { showNetworkError((currentLang==="te"?data.message_te:data.message_en)||t("invalidImage")); return; }
      lastPredictData = data;
      renderResult(data);
      showView("result");
    } catch(_) {
      clearTimeout(timer);
      showNetworkError(t("networkError"));
    }
  }
  function showNetworkError(msg) {
    $("loadingSpinner").classList.add("hidden");
    $("loadingTitle").textContent = t("problem");
    $("loadingMsg").textContent = msg;
    $("networkRetryBox").classList.remove("hidden");
  }
  $("btnRetryPredict").addEventListener("click", () => { if (selectedFile) runPredict(); else showView("home"); });
  $("btnBackHomeFromError").addEventListener("click", () => showView("home"));
  $("btnResultRetake").addEventListener("click", () => { selectedFile=null; showView("home"); });
  $("btnResultHome").addEventListener("click", () => { selectedFile=null; showView("home"); });

  function setBanner(text, cls) {
    const b = $("resultBanner");
    b.textContent = text;
    b.className = "result-banner " + cls;
  }

  function renderResult(d) {
    const whatToCheck = $("whatToCheckSection");
    const safeSteps = $("safeStepsSection");
    const retakeGuide = $("retakeGuide");
    const kvk = $("kvkWarning");
    whatToCheck.classList.add("hidden");
    safeSteps.classList.add("hidden");
    retakeGuide.classList.add("hidden");
    kvk.classList.add("hidden");
    $("resultSub").textContent = "";
    const display = currentLang === "te" ? d.display_te : d.display_en;
    const message = currentLang === "te" ? d.message_te : d.message_en;
    const status = d.status;
    const confidence = $("resultConfidence");
    confidence.textContent = typeof d.confidence === "number" && (status === "disease" || status === "healthy")
      ? t("confidenceLabel") + " · " + (d.confidence*100).toFixed(1) + "%" : "";
    const guidance = $("modelGuidance");
    guidance.replaceChildren();
    const te = currentLang === "te";
    const guides = d.guide ? [d] : (d.matches || []).filter(m => m.guide);
    const label = (en, telugu) => te ? telugu : en;
    function add(parent, tag, text) {
      const el = document.createElement(tag);
      el.textContent = text;
      parent.append(el);
      return el;
    }
    if (guides.length) {
      const signs = [
        ["blast", "Spindle-shaped spots with grey centres", "రెండు చివర్లు సన్నగా, మధ్యలో బూడిద రంగు మచ్చలు"],
        ["brown_spot", "Brown spots on leaves or grain husks", "ఆకులు లేదా గింజల పొట్టుపై గోధుమ మచ్చలు"],
        ["sheath_blight", "Patches near the waterline on the lower sheath", "నీటి మట్టం దగ్గర ఆకు తొడుగుపై మచ్చలు"],
        ["bacterial_leaf_blight", "Yellow streaks along the leaf edge", "ఆకు అంచు వెంబడి పసుపు చారలు"],
        ["tungro", "Short plants with yellow or orange leaves", "పసుపు లేదా నారింజ రంగు ఆకులతో పొట్టి మొక్కలు"]
      ];
      const chooser = add(guidance, "section", "");
      chooser.className = "sign-chooser";
      add(chooser, "h3", label("What can you see?", "మీకు ఏ లక్షణాలు కనిపిస్తున్నాయి?"));
      add(chooser, "p", label("Select a sign to read its guide. This does not change the scan.",
        "వివరాల కోసం లక్షణాన్ని ఎంచుకోండి. స్కాన్ ఫలితం మారదు.")).className = "guide-note";
      const choices = add(chooser, "div", "");
      choices.className = "sign-choices";
      for (const [key, en, telugu] of signs) {
        if (![...guides, ...(d.library || [])].some(m => m.key === key)) continue;
        const button = add(choices,"button",label(en,telugu));
        button.type = "button";
        button.addEventListener("click", () => {
          const target = guidance.querySelector('[data-key="' + key + '"]');
          const parent = target.closest(".guide-library");
          if (parent) parent.open = true;
          target.open = true;
          target.querySelector("summary").focus({preventScroll:true});
          target.scrollIntoView({block:"start"});
        });
      }
      if (!choices.children.length) chooser.remove();
      add(guidance,"h3",label("Photo matches to compare","ఫోటోతో పోల్చాల్సిన లక్షణాలు"));
      let library;
      const extra = d.library || [];
      [...guides, ...extra].forEach((m,i) => {
        if (i === guides.length) {
          library = add(guidance, "details", "");
          library.className = "guide-library";
          add(library, "summary", label("Browse other guides", "ఇతర తెగుళ్ల వివరాలు"));
          add(library, "p", label("For reference only. These are outside the top matches.",
            "ఇవి సమాచారం కోసం మాత్రమే. ఫోటోకు వచ్చిన ప్రధాన పోలికలు కావు.")).className = "guide-note";
          library.addEventListener("toggle", () => {
            if (!library.open) library.querySelectorAll("details").forEach(el => el.open = false);
          });
        }
        const g = m.guide;
        const card = add(library || guidance, "details", "");
        card.className = "leaf-guide";
        card.name = "leaf-guides";
        card.dataset.key = m.key || d.disease_key;
        card.addEventListener("toggle", stopAudio);
        card.open = i === 0 && status !== "review";
        const heading = add(card, "summary", m["display_"+currentLang]);
        if (te) add(heading, "small", m.display_en);
        if (m.key === "healthy") heading.title = label("Health is unconfirmed","ఆరోగ్యం నిర్ధారణ కాలేదు");
        const body = add(card, "div", "");
        body.className = "guide-body";
        add(body, "h4", (m.key || d.disease_key) === "healthy" ?
          label("What this means","దీని అర్థం") : label("Why it happens","ఎందుకు వస్తుంది"));
        add(body, "p", g["cause_"+currentLang]);
        add(body, "h4", label("What to check","ఏమి పరిశీలించాలి"));
        add(body, "p", g["check_"+currentLang]);
        add(body, "h4", label("What to do next","తర్వాత ఏం చేయాలి"));
        const steps = add(body, "ol", "");
        g["advice_"+currentLang].forEach(step => add(steps,"li",step));
        if (g.reference) {
          for (const [url,title] of [[g.reference,g.source],[g.vector_reference,"ICAR–NRRI · Tungro advisory"]]) {
            if (!url) continue;
            const link = add(body,"a",title+" ↗");
            link.href = url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
          }
        }
        if (!g.expert_reviewed) add(body,"small",label("Local expert review pending","స్థానిక నిపుణుల సమీక్ష ఇంకా జరగలేదు"));
      });
    }

    if (status === "disease") {
      setBanner(t("mayBeDisease"), "banner-disease");
      $("resultHeadline").textContent = display || t("diseaseDefault");
      $("resultSub").textContent = t("notConfirmed");
      if (!guides.length) whatToCheck.classList.remove("hidden");
      if (!guides.length) safeSteps.classList.remove("hidden");
      kvk.classList.remove("hidden");
    } else if (status === "healthy") {
      setBanner(t("looksHealthy"), "banner-healthy");
      $("resultHeadline").textContent = display || t("healthyDefault");
      $("resultSub").textContent = t("healthyWrong");
      if (!guides.length) whatToCheck.classList.remove("hidden");
      if (!guides.length) safeSteps.classList.remove("hidden");
      kvk.classList.remove("hidden");
    } else if (status === "review") {
      setBanner(currentLang === "te" ? "మరింత పరిశీలన అవసరం" : "Further review needed", "banner-unsure");
      $("resultHeadline").textContent = label("Check the leaf signs", "ఆకు లక్షణాలు పరిశీలించండి");
      $("resultSub").textContent = label("No single match was reliable. Disease is still possible.", "ఒక్క పోలికను కూడా నిర్ధారించలేకపోయాం. తెగులు ఉండవచ్చు.");
      kvk.classList.remove("hidden");
    } else if (status === "experimental") {
      setBanner(currentLang === "te" ? "నిర్ధారణ కాని దగ్గరి పోలిక" : "Closest match · unconfirmed", "banner-unsure");
      $("resultHeadline").textContent = display || "";
      $("resultSub").textContent = message || "";
      kvk.classList.remove("hidden");
    } else if (status === "uncertain") {
      setBanner(t("unsure"), "banner-unsure");
      $("resultHeadline").textContent = d.reason === "validation_required"
        ? (currentLang === "te" ? "మోడల్ ధృవీకరణ జరుగుతోంది" : "Model validation required")
        : t("unsureHeadline");
      $("resultSub").textContent = message || "";
      if (!["validation_required","experimental_no_match"].includes(d.reason)) retakeGuide.classList.remove("hidden");
    } else if (status === "non_rice") {
      setBanner(t("nonRice"), "banner-reject");
      $("resultHeadline").textContent = t("nonRiceHeadline");
      $("resultSub").textContent = message || "";
      retakeGuide.classList.remove("hidden");
    } else if (status === "blurry_or_dark") {
      setBanner(t("blurryOrDark"), "banner-reject");
      $("resultHeadline").textContent = t("blurryOrDarkHeadline");
      $("resultSub").textContent = message || "";
      retakeGuide.classList.remove("hidden");
    } else {
      setBanner(t("unsure"), "banner-unsure");
      $("resultHeadline").textContent = t("problem");
      $("resultSub").textContent = message || "";
      retakeGuide.classList.remove("hidden");
    }
    const parts = [];
    if (status === "review") {
      parts.push(display || "", message || "");
      (d.matches || []).forEach(m => parts.push(currentLang === "te" ? m.display_te : m.display_en));
    } else if (status === "experimental") {
      parts.push(display || "", message || "");

    } else if (status === "disease") {
      parts.push(t("mayBeDisease"), display || t("diseaseDefault"), t("notConfirmed"));
      parts.push(t("whatToCheckTitle"), t("checkItem1"), t("checkItem2"), t("checkItem3"));
      if (!guides.length) parts.push(t("safeStepsTitle"), t("safeStep1"), t("safeStep2"), t("safeStep3"));
      parts.push(t("kvkReminder"));
    } else if (status === "healthy") {
      parts.push(t("looksHealthy"), display || t("healthyDefault"), t("healthyWrong"));
      parts.push(t("whatToCheckTitle"), t("checkItem1"), t("checkItem2"), t("checkItem3"));
      if (!guides.length) parts.push(t("safeStepsTitle"), t("safeStep1"), t("safeStep2"), t("safeStep3"));
      parts.push(t("kvkReminder"));
    } else {
      parts.push($("resultHeadline").textContent);
      if (message) parts.push(message);
      if (!["validation_required","experimental_no_match"].includes(d.reason)) parts.push(t("retakeGuideTitle"), t("guideClose"), t("guideSharp"), t("guideDaylight"));
    }
    lastSpeakText = parts.filter(Boolean).join(" ");
    updateVoiceUI();
  }

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const micBtn = $("btnMic");
  const micStatus = $("micStatus");
  function updateMicVisibility() {
    if (!SpeechRecognition) { micBtn.classList.add("hidden"); micStatus.textContent = ""; }
    else { micBtn.classList.remove("hidden"); }
  }
  function refreshVoices() {
    currentVoice = null;
    if (!("speechSynthesis" in window)) return;
    const voices = window.speechSynthesis.getVoices() || [];
    if (currentLang === "te") {
      currentVoice = voices.find(v => (v.lang||"").toLowerCase()==="te-in") || voices.find(v => (v.lang||"").toLowerCase().startsWith("te")) || null;
    } else {
      currentVoice = voices.find(v => (v.lang||"").toLowerCase()==="en-in") || voices.find(v => (v.lang||"").toLowerCase().startsWith("en")) || null;
    }
  }
  function updateVoiceUI() {
    const notice = $("voiceNotice");
    const btn = $("btnListen");
    const label = $("btnListenLabel");
    if (currentLang === "te" && !currentVoice && $("modelGuidance").querySelector("details")) {
      btn.disabled = false;
      label.textContent = t("listen");
      notice.textContent = "తెలుగు ఆడియో • పరికరంలోనే వినండి";
      notice.classList.remove("hidden");
      return;
    }
    if (!("speechSynthesis" in window)) { btn.disabled = true; label.textContent = t("noVoiceBtn"); notice.textContent = t("voiceNotSupported"); notice.classList.remove("hidden"); return; }
    if (!currentVoice) { btn.disabled = true; label.textContent = t("noVoiceBtn"); notice.textContent = t("voiceMissing"); notice.classList.remove("hidden"); }
    else { btn.disabled = false; label.textContent = t("listen"); notice.classList.add("hidden"); }
  }
  if ("speechSynthesis" in window) {
    window.speechSynthesis.onvoiceschanged = () => { refreshVoices(); updateVoiceUI(); };
    setTimeout(() => { refreshVoices(); updateVoiceUI(); }, 500);
  }
  function speakText(text) {
    if (!text || !currentVoice || !("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = currentLang === "te" ? "te-IN" : "en-IN";
    u.voice = currentVoice;
    window.speechSynthesis.speak(u);
  }
  $("btnListen").addEventListener("click", () => {
    const guide = $("modelGuidance").querySelector(".leaf-guide[open]");
    stopAudio();
    if (currentLang === "te" && !currentVoice) {
      localAudio = new Audio("/audio/" + (guide?.dataset.key || "review") + ".wav");
      localAudio.play().catch(() => { $("voiceNotice").textContent = t("voiceMissing"); });
      return;
    }
    if (!guide) return speakText(lastSpeakText);
    const intro = [$("resultSub").textContent, t("kvkReminder")];
    const content = Array.from(guide.querySelectorAll("summary,h4,p,li,small"), el => el.textContent);
    speakText([...intro, ...content].join(". "));
  });

  micBtn.addEventListener("click", () => {
    if (!SpeechRecognition) return;
    const rec = new SpeechRecognition();
    rec.lang = currentLang === "te" ? "te-IN" : "en-IN";
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    micStatus.textContent = t("voiceListening");
    rec.start();
    rec.onresult = (ev) => {
      const text = ev.results[0][0].transcript || "";
      micStatus.textContent = t("voiceHeard") + text;
      const lowered = text.toLowerCase();
      const keywords = (I18N[currentLang] && I18N[currentLang].voiceKeywords) || [];
      const isWeather = keywords.some(k => k && lowered.includes(k.toLowerCase()) && (k === "\u0c35\u0c3e\u0c24\u0c3e\u0c35\u0c30\u0c23\u0c02" || k === "weather"));
      const isRice = keywords.some(k => k && lowered.includes(k.toLowerCase()) && !(k === "\u0c35\u0c3e\u0c24\u0c3e\u0c35\u0c30\u0c23\u0c02" || k === "weather"));
      if (isWeather) { speakText(t("voiceWeatherHint")); $("btnWeatherGeo").scrollIntoView({behavior:"smooth", block:"center"}); }
      else if (isRice) speakText(t("voiceRiceSelected"));
      else speakText(t("voiceNotUnderstood"));
    };
    rec.onerror = () => { micStatus.textContent = t("voiceError"); };
    rec.onend = () => { if (micStatus.textContent === t("voiceListening")) micStatus.textContent = t("voiceStopped"); };
  });

  const weatherBox = $("weatherBox");
  let weatherRequest = 0;
  let lastWeatherLocation = null;
  function clearWeatherDisplay() {
    lastWeatherData = null;
    lastWeatherLocation = null;
    $("weatherLocation").hidden = true;
    $("rainForecast").hidden = true;
    $("rainForecast").replaceChildren();
  }
  async function fetchWeather(lat, lon, locationKey = "locationManual") {
    const request = ++weatherRequest;
    clearWeatherDisplay();
    $("rainForecast").hidden = true;
    $("rainForecast").replaceChildren();
    weatherBox.textContent = t("weatherLoading");
    try {
      const res = await fetch(`/weather?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}`);
      const data = await res.json();
      if (request !== weatherRequest) return;
      lastWeatherData = data;
      lastWeatherLocation = {lat, lon, locationKey};
      renderWeather(data);
    } catch(_) {
      if (request !== weatherRequest) return;
      clearWeatherDisplay();
      weatherBox.textContent = t("weatherError");
      $("weatherAttribution").textContent = t("attributionPrefix") + "Open-Meteo.com";
    }
  }
  function renderWeather(data) {
    if (!data) return;
    const attr = data.attribution || "Weather data by Open-Meteo.com";
    $("weatherAttribution").textContent = attr;
    $("rainForecast").hidden = true;
    $("rainForecast").replaceChildren();
    if (data.ok === false) {
      const msg = currentLang === "te" ? data.message_te : data.message_en;
      weatherBox.textContent = msg || t("weatherUnavailable");
      return;
    }
    let summary;
    if (currentLang === "te") {
      summary = data.summary_te || t("weatherSummary", { temp:data.temp_c, hum:data.humidity, wind:data.wind_kmh });
    } else {
      summary = t("weatherSummary", { temp:data.temp_c, hum:data.humidity, wind:data.wind_kmh, cond:data.condition_en || t("weatherConditionFallback") });
    }
    weatherBox.textContent = summary;
    const location = $("weatherLocation");
    if (lastWeatherLocation) {
      const {lat,lon,locationKey} = lastWeatherLocation;
      const coords = Number(lat).toFixed(2) + "°, " + Number(lon).toFixed(2) + "°";
      location.textContent = (locationKey === "kphb" ? "KPHB · Hyderabad" : t(locationKey)) + " · " + coords;
      location.hidden = false;
    }
    renderRainForecast(data);
  }
  function renderRainForecast(data) {
    const root = $("rainForecast");
    if (!Array.isArray(data.daily) || !data.daily.length) return;
    const make = (tag, cls, text) => {
      const el = document.createElement(tag);
      if (cls) el.className = cls;
      if (text != null) el.textContent = text;
      return el;
    };
    const locale = currentLang === "te" ? "te-IN" : "en-IN";
    const number = n => typeof n === "number" && Number.isFinite(n) ? String(Math.round(n*10)/10) : "—";
    root.append(make("h3","rain-title",t("rainOutlook")));
    root.append(make("p","rain-caption",t("rainChance") + " · " + t("rainAmount")));
    const list = make("div","rain-days");
    data.daily.forEach((day,i) => {
      const date = new Date(day.date + "T12:00:00");
      const label = i === 0 ? t("rainToday") : new Intl.DateTimeFormat(locale,{weekday:"short",day:"numeric",month:"short"}).format(date);
      const row = make("div","rain-day");
      const top = make("div","rain-day-top");
      top.append(make("strong","",label),make("span","rain-values",number(day.rain_chance) + "% · " + number(day.rain_mm) + " mm"));
      const track = make("div","rain-track");
      const fill = make("span","rain-fill");
      fill.style.width = (typeof day.rain_chance === "number" ? Math.max(0,Math.min(100,day.rain_chance)) : 0) + "%";
      track.append(fill); row.append(top,track); list.append(row);
    });
    root.append(list);
    if (Array.isArray(data.hourly) && data.hourly.length) {
      const details = make("details","rain-hourly");
      details.append(make("summary","",t("rainHours")));
      const hours = make("div","rain-hours-grid");
      data.hourly.forEach(hour => {
        const cell = make("div","rain-hour");
        cell.append(make("span","",String(hour.time).slice(11,16)),make("strong","",number(hour.rain_chance) + "%"));
        hours.append(cell);
      });
      details.append(hours); root.append(details);
    }
    root.append(make("p","rain-note",t("rainEstimate")));
    root.hidden = false;
  }
  function manualWeather(reason) {
    document.querySelector(".manual-weather").open = true;
    weatherBox.textContent = t(reason);
  }
  $("btnWeatherKphb").addEventListener("click", () => fetchWeather(17.48,78.39,"kphb"));
  function requestDeviceWeather() {
    const request = ++weatherRequest;
    clearWeatherDisplay();
    if (!window.isSecureContext) { manualWeather("gpsNeedsHttps"); return; }
    if (!navigator.geolocation) { manualWeather("weatherNoGps"); return; }
    weatherBox.textContent = t("weatherWaitingLocation");
    navigator.geolocation.getCurrentPosition(
      pos => { if (request === weatherRequest) fetchWeather(pos.coords.latitude, pos.coords.longitude, "locationDevice"); },
      err => {
        if (request !== weatherRequest) return;
        manualWeather(err.code === 1 ? "gpsDeniedHelp" : "gpsUnavailableHelp");
      },
      { timeout:15000, maximumAge:300000, enableHighAccuracy:true }
    );
  }
  $("btnWeatherGeo").addEventListener("click", requestDeviceWeather);
  $("btnWeatherKrishna").addEventListener("click", () => fetchWeather(16.5, 80.6, "locationKrishna"));
  $("btnWeatherManual").addEventListener("click", () => {
    const lat = parseFloat($("latInput").value);
    const lon = parseFloat($("lonInput").value);
    if (!Number.isFinite(lat) || !Number.isFinite(lon) || Math.abs(lat)>90 || Math.abs(lon)>180) { weatherBox.textContent = t("weatherEnterCoords"); return; }
    fetchWeather(lat, lon);
  });

  $("btnLangTe").addEventListener("click", () => setLanguage("te"));
  $("btnLangEn").addEventListener("click", () => setLanguage("en"));
  $("btnChooseTe").addEventListener("click", () => { $("langChooser").classList.add("hidden"); setLanguage("te"); showView("home"); });
  $("btnChooseEn").addEventListener("click", () => { $("langChooser").classList.add("hidden"); setLanguage("en"); showView("home"); });

  const saved = getSavedLang();
  $("langChooser").classList.add("hidden");
  setLanguage(saved || "en", {save:false});
  showView("home");
  fetch("/health").then(r => r.json()).then(h => {
    $("experimentalOption").hidden = !h.experimental_available;
  }).catch(() => {});
  requestDeviceWeather();
})();

