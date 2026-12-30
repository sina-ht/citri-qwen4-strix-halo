require_relative 'base'

class Citri::Engine::Qwen4::StrixHalo
  module Support
    def self.validate_model(model, capacity)
      raise ArgumentError, 'expected a qwen4exp checkpoint' unless model.metadata['general.architecture'] == 'qwen4exp'
      maximum = model.metadata.fetch('qwen4exp.context_length')
      raise ArgumentError, "context size must be between 1 and #{maximum}" unless capacity.between?(1, maximum)
    end

    def self.dflash2_adaptive_default?(model, tokens)
      tokens < 64 || tokens > 256
    end

    def self.validate_rope_options(options)
      opts = options || {}
      if opts[:rope_scaling_type]
        type = opts[:rope_scaling_type].to_s.downcase
        raise ArgumentError, "unsupported rope scaling type #{type}" unless %w[none linear yarn].include?(type)
      end
      if opts[:rope_scale] && opts[:rope_scale].to_f <= 0.0
        raise ArgumentError, 'rope scale must be positive'
      end
      if opts[:rope_freq_base] && opts[:rope_freq_base].to_f <= 0.0
        raise ArgumentError, 'rope base frequency must be positive'
      end
      if opts[:rope_freq_scale] && opts[:rope_freq_scale].to_f <= 0.0
        raise ArgumentError, 'rope frequency scale must be positive'
      end
      if opts[:yarn_orig_ctx] && opts[:yarn_orig_ctx].to_i <= 0
        raise ArgumentError, 'yarn original context must be positive'
      end
      if opts[:yarn_ext_factor] && opts[:yarn_ext_factor].to_f < 0.0
        raise ArgumentError, 'yarn extrapolation factor must be nonnegative'
      end
      if opts[:yarn_attn_factor] && opts[:yarn_attn_factor].to_f < 0.0
        raise ArgumentError, 'yarn attention factor must be nonnegative'
      end
      if opts[:yarn_beta_slow] && opts[:yarn_beta_slow].to_f <= 0.0
        raise ArgumentError, 'yarn beta slow must be positive'
      end
      if opts[:yarn_beta_fast] && opts[:yarn_beta_fast].to_f <= 0.0
        raise ArgumentError, 'yarn beta fast must be positive'
      end
    end
  end
end
