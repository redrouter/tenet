interface Format {
  label: string;
  note: string;
  instructions?: string;
  importSource?: string;
}

// Output names and supported imports come from docs/exports.md.
const formats = new Map<string, Format>(Object.entries({
  llamacpp: {
    label: "llama.cpp · GGUF control vector",
    note: "Writes a .llamacpp.gguf control vector. Exports that use block zero are refused.",
    instructions: "Use the saved GGUF as a control vector in llama.cpp.",
    importSource: "A llama.cpp GGUF control vector",
  },
  glp: {
    label: "GLP · GGUF",
    note: "Writes a .glp.gguf file.",
    instructions: "Use the saved .glp.gguf file with GLP.",
    importSource: "A GLP GGUF file",
  },
  easysteer: {
    label: "EasySteer · GGUF",
    note: "Writes a .easysteer.gguf file or, in erase mode, a folder of GGUF files and invocation.json.",
    instructions: "For an erase export, keep invocation.json with the GGUF files and use it for the invocation.",
    importSource: "An EasySteer GGUF file or an erase export folder with invocation.json and its GGUF files",
  },
  svec: {
    label: "SVEC · JSON vector",
    note: "Writes a .svec JSON file and a .svec.json sidecar.",
    instructions: "Keep the .svec.json sidecar with the .svec file.",
    importSource: "A .svec JSON file and its .svec.json sidecar",
  },
  obliteratus: {
    label: "OBLITERATUS · Concept pack",
    note: "Writes a .safetensors concept pack and a JSON companion file.",
    instructions: "Keep the JSON companion file with the .safetensors concept pack.",
    importSource: "An OBLITERATUS .safetensors concept pack and its JSON companion file",
  },
  lora: {
    label: "LoRA · PEFT adapter",
    note: "Writes a PEFT adapter folder.",
  },
  merged: {
    label: "Merged weights · Checkpoint",
    note: "Writes a weight-edited checkpoint and README.",
  },
}));

export const formatInfo = (id: string): Format => formats.get(id) ?? {
  label: "Other format",
  note: "See the conversion documentation for format details.",
};
