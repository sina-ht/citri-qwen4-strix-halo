require_relative 'base'
require_relative 'core'

class Citri::Engine::Qwen4::StrixHalo
  # Models named by -m, fetched from the Hugging Face Hub into its cache.
  # AtomicChat's stock Qwen4-35B-A3B-Uncensored Q8_0 target is two shards in
  # the same repository; Unsloth's Q8_0 target has the same shard naming.
  module Models
    PRESETS = {
      'atomic:q8_0' => ['AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF', 'Qwen4-35B-A3B-Uncensored-Q8_0-00001-of-00002.gguf'],
      'unsloth:q8_0' => ['unsloth/Qwen4-35B-A3B-GGUF', 'Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf']
    }.freeze
    DEFAULT = 'atomic:q8_0'
    # gufo-org's BF16 conversion of RadixArk's drafter; DraftGraph loads its
    # matrices as Q8_0. A local Q8_0 drafter with BF16 selector tables is also
    # accepted.
    DRAFT_REPO = 'gufo-org/Qwen4-35B-A3B-DFlash2-GGUF'
    DRAFT = 'Qwen4-35B-A3B-DFlash2-BF16.gguf'
    MMPROJ = {
      'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF' => 'mmproj-Qwen4-35B-A3B-BF16.gguf',
      'unsloth/Qwen4-35B-A3B-GGUF' => 'mmproj-BF16.gguf'
    }.freeze

    module_function

    # Returns local paths for the target, the drafter and the projector.
    # draft and vision: nil takes the preset's, true requires it, false
    # turns it off; a draft or mmproj path is used as given.
    def resolve(model, draft, vision, mmproj)
      preset = PRESETS[model]
      unless preset
        raise ArgumentError, "model not found: #{model} (presets: #{PRESETS.keys.join(', ')})" unless File.file?(model)
        raise ArgumentError, '--enable-draft needs a preset model; give --draft FILE' if draft == true
        raise ArgumentError, '--enable-vision needs a preset model; give --mmproj FILE' if vision == true && !mmproj
        if model.match?(/-00001-of-00002\.gguf\z/)
          second = model.sub(/-00001-of-00002\.gguf\z/, '-00002-of-00002.gguf')
          raise ArgumentError, "second shard not found: #{second}" unless File.file?(second)
        end
        return [model, draft.is_a?(String) ? draft : nil, vision == false ? nil : mmproj]
      end
      repo, first = preset
      target = Citri::HFCache.fetch(repo, first)
      second = first.sub(/-00001-of-00002\.gguf\z/, '-00002-of-00002.gguf')
      Citri::HFCache.fetch(repo, second)
      draft = Citri::HFCache.fetch(DRAFT_REPO, DRAFT) unless draft == false || draft.is_a?(String)
      mmproj ||= Citri::HFCache.fetch(repo, MMPROJ.fetch(repo)) unless vision == false
      [target, draft || nil, vision == false ? nil : mmproj]
    end
  end
end
