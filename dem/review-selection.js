(() => {
  const menu = document.querySelector(".menu");
  menu.hidden = false;
  menu.addEventListener("click", () => {
    menu.setAttribute("aria-expanded", String(menu.getAttribute("aria-expanded") !== "true"));
  });

  const search = document.querySelector("#source-search");
  if (search) {
    const options = document.querySelectorAll(".source-option");
    const result = document.querySelector("#source-result");
    const submit = document.querySelector(".import-footer button");
    const path = document.querySelector("#import-path");
    const all = document.querySelector('.source-option input[value="all"]');
    const hint = document.querySelector("#path-hint");
    const defaultHint = hint.textContent;
    function filterSources() {
      const query = search.value.trim().toLowerCase();
      let matches = 0;
      for (const option of options) {
        const radio = option.querySelector("input");
        const name = option.querySelector("span").firstChild.textContent;
        option.hidden = !name.toLowerCase().includes(query) && !radio.value.includes(query);
        radio.disabled = option.hidden;
        if (option.hidden) radio.checked = false;
        else matches++;
      }
      for (const group of document.querySelectorAll(".source-group")) {
        group.hidden = !group.querySelector(".source-option:not([hidden])");
      }
      result.textContent = matches ? "" : "No tools match. Try another name.";
      submit.disabled = !matches;
      const multiple = Boolean(all?.checked);
      hint.textContent = multiple ? "Choose one tool to import a specific file or folder." : defaultHint;
      path.setCustomValidity(multiple && path.value.trim() ? hint.textContent : "");
    }
    search.closest("label").hidden = false;
    search.addEventListener("input", filterSources);
    search.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        document.querySelector(".source-option:not([hidden]) input")?.focus();
      }
    });
    path.addEventListener("input", filterSources);
    search.form.addEventListener("change", filterSources);
    window.addEventListener("pageshow", filterSources);
    filterSources();
  }

  const form = document.querySelector("#chat-approval");
  if (!form) return;
  const count = document.querySelector("#selection-count");
  const selectAll = document.querySelector("#select-all-chats");
  const chats = Array.from(form.elements).filter(
    (control) => control.name === "chat_id" && !control.disabled,
  );
  const approve = document.querySelector("#approve-selected");
  const exportChats = document.querySelector("#chat-export");

  function updateSelection() {
    const selected = chats.filter((chat) => chat.checked);
    count.textContent = selected.length ? `${selected.length} selected` : "";
    selectAll.checked = selected.length === chats.length;
    selectAll.indeterminate = selected.length > 0 && selected.length < chats.length;
    if (approve) {
      const pending = selected.filter((chat) => chat.hasAttribute("data-pending")).length;
      approve.disabled = pending === 0;
      approve.textContent = pending ? `Approve selected chats (${pending})` : "Approve selected chats";
    }
    if (exportChats) {
      exportChats.disabled = selected.length > 0 && !selected.some((chat) => chat.hasAttribute("data-approved"));
    }
  }

  selectAll.addEventListener("change", () => {
    for (const chat of chats) {
      chat.checked = selectAll.checked;
    }
    updateSelection();
  });
  for (const chat of chats) {
    chat.addEventListener("change", updateSelection);
  }
  selectAll.closest("label").hidden = false;
  updateSelection();
  window.addEventListener("pageshow", updateSelection);
})();
