import { useId, useRef, type ReactNode } from "react";

type Field = HTMLInputElement | HTMLSelectElement | HTMLTextAreaElement;
const isField = (node: EventTarget | null): node is Field =>
  node instanceof HTMLInputElement || node instanceof HTMLSelectElement || node instanceof HTMLTextAreaElement;

export function TaskForm({ label, onSubmit, busy, children }: {
  label: string; onSubmit(form: HTMLFormElement): void; busy?: boolean; children: ReactNode;
}) {
  const prefix = useId();
  const serial = useRef(0);
  const touched = useRef(new WeakSet<Field>());
  const errors = useRef(new WeakMap<Field, HTMLSpanElement>());
  const locked = useRef(false);
  const composing = useRef(false);
  function validate(field: Field) {
    const message = field.willValidate ? field.validationMessage : "";
    let error = errors.current.get(field);
    if (!message && !error) return true;
    if (!error) {
      error = document.createElement("span");
      error.id = prefix + ++serial.current;
      error.className = "error";
      error.setAttribute("role", "alert");
      // After the wrapping label, so the message stays out of the field's accessible name.
      (field.closest("label") ?? field).insertAdjacentElement("afterend", error);
      field.setAttribute("aria-describedby", [field.getAttribute("aria-describedby"), error.id].filter(Boolean).join(" "));
      errors.current.set(field, error);
    }
    if (message) {
      if (error.textContent !== message) error.textContent = message;
      field.setAttribute("aria-invalid", "true");
      return false;
    }
    const ids = field.getAttribute("aria-describedby")?.split(/\s+/).filter((id) => id !== error.id).join(" ");
    if (ids) field.setAttribute("aria-describedby", ids);
    else field.removeAttribute("aria-describedby");
    field.removeAttribute("aria-invalid");
    error.remove();
    errors.current.delete(field);
    return true;
  }
  return <form className="form" aria-label={label} noValidate aria-busy={!!busy}
    onCompositionStart={() => { composing.current = true; }} onCompositionEnd={() => { composing.current = false; }}
    onChange={({ target }) => {
      if (isField(target)) {
        touched.current.add(target);
        if (errors.current.has(target)) validate(target);
      }
    }} onBlur={({ target }) => { if (isField(target) && touched.current.has(target)) validate(target); }}
    onKeyDown={(e) => {
      if (e.key !== "Enter" || composing.current || e.nativeEvent.isComposing || e.keyCode === 229) return;
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const button = e.currentTarget.querySelector<HTMLButtonElement>('button[type=submit],button:not([type]),input[type=submit]');
        if (!busy && !button?.disabled) e.currentTarget.requestSubmit(button ?? undefined);
      }
    }} onSubmit={async (e) => {
      e.preventDefault();
      if (busy || locked.current || composing.current) return;
      const form = e.currentTarget;
      const invalid = Array.from(form.elements).filter(isField).find((field) => !validate(field));
      if (invalid) {
        for (let parent = invalid.parentElement; parent && parent !== form; parent = parent.parentElement)
          if (parent instanceof HTMLDetailsElement) parent.open = true;
        invalid.focus();
        return;
      }
      locked.current = true;
      try { await onSubmit(form); } finally { locked.current = false; }
    }}>{children}</form>;
}
