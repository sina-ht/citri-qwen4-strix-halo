require_relative 'strixhalo/base'
require_relative 'strixhalo/support'
require_relative 'strixhalo/core'
require_relative 'strixhalo/models'
require_relative 'strixhalo/chat'
require_relative 'strixhalo/prompt_cache'

class Citri::Engine::Qwen4::StrixHalo
  include Citri::OpenAI

  def self.valid_options
    {
      '-m, --model SPEC' => "#{Models::PRESETS.keys.join(' or ')}, downloaded from the Hugging Face Hub, or the first shard of a local GGUF (default #{Models::DEFAULT})",
      '--context-size N' => 'Context capacity in tokens (default 262144, or less to fit in GPU memory)',
      '--gpu INDEX' => 'Vulkan GPU index (default: a Strix Halo RDNA 3.5 GPU, else another RDNA3 Radeon)',
      '--draft FILE' => 'Use this Q8_0 or BF16 DFlash2 drafter (default: the preset\'s, gufo-org\'s BF16)',
      '--disable-draft' => 'Decode without a drafter',
      '--mmproj FILE' => 'Accept images, encoded with this vision projector GGUF (default: the preset\'s)',
      '--disable-vision' => 'Accept no images',
      '--looped FILE' => 'Use the three-pass Qwen4 adapter (.safetensors, default off)',
      '--enable-langfix' => 'Apply LangFix v4 to answer tokens (default off)',
      '--enable-progress-report' => 'Report prompt processing and decoding progress to stderr (llama-server style, default off)',
      '--model-id NAME' => 'Model ID reported by the API (default: the GGUF general.name)',
      '--max-output-tokens N' => 'Output token cap (default remaining context)',
      '--seed N' => 'Sampling seed (default random per request)',
      '--reasoning LEVEL' => "Qwen4 effort: #{Sampling::EFFORTS.join(', ')} (default #{Sampling::DEFAULT_EFFORT})",
      '--temperature N' => 'Sampling temperature (default 1.0, or 0.7 with reasoning off; 0 for greedy)',
      '--reasoning-temperature N' => 'Temperature during reasoning (defaults to --temperature)',
      '--top-p P' => 'Nucleus probability (default 0.95, or 0.80 with reasoning off)',
      '--top-k K' => 'Candidate count from 1 to 64 (default 20)',
      '--min-p P' => 'Minimum probability relative to the most likely token (default 0)',
      '--presence-penalty N' => 'Presence penalty for recent tokens (default 0, or 1.5 with reasoning off)',
      '--repetition-penalty N' => 'Repetition penalty for recent tokens (default 1)',
      '--rope-scaling TYPE' => 'RoPE scaling method: none, linear, or yarn (default from model metadata)',
      '--rope-scale N' => 'RoPE context scaling factor N (sets frequency scale 1/N)',
      '--rope-freq-base N' => 'RoPE base frequency (default from model)',
      '--rope-freq-scale N' => 'RoPE frequency scaling factor (default from model)',
      '--yarn-orig-ctx N' => 'YaRN original context size (default model context)',
      '--yarn-ext-factor N' => 'YaRN extrapolation mix factor (default 1.0 for yarn, 0 otherwise)',
      '--yarn-attn-factor N' => 'YaRN attention magnitude factor (default 1.0)',
      '--yarn-beta-slow N' => 'YaRN high correction dim beta slow (default 1.0)',
      '--yarn-beta-fast N' => 'YaRN low correction dim beta fast (default 32.0)',
      '--parallel N' => 'Requests that take turns; more wait (default 1)',
      '--gpu-sessions N' => 'Sessions kept in GPU memory (default: as many as fit beside the image encoder)',
      '--cache-sessions N' => 'Deprecated, has no effect: --cache-size alone limits the prompt cache',
      '--cache-storage MODE' => 'Prompt cache storage: file or ram (default ram)',
      '--cache-size MIB' => 'Prompt cache budget in MiB (default 4096)'
    }
  end

  attr_reader :model_id, :context_size, :default_seed, :max_output_tokens, :parallel

  # Options arrive as strings from the command line; Ruby callers may pass
  # numbers and symbols.
  def initialize(model: Models::DEFAULT, context_size: nil, gpu: nil, draft: nil, vision: nil, mmproj: nil, looped: nil, langfix: false, model_id: nil,
                 max_output_tokens: nil, seed: nil, reasoning: Sampling::DEFAULT_EFFORT, temperature: nil, reasoning_temperature: nil,
                 top_p: nil, top_k: nil, min_p: nil, presence_penalty: nil, repetition_penalty: nil, parallel: 1, gpu_sessions: nil,
                 cache_sessions: nil, cache_storage: :ram, cache_size: 4096, progress_report: false,
                 rope_scaling: nil, rope_scale: nil, rope_freq_base: nil, rope_freq_scale: nil,
                 yarn_orig_ctx: nil, yarn_ext_factor: nil, yarn_attn_factor: nil, yarn_beta_slow: nil, yarn_beta_fast: nil)
    explicit = !context_size.nil?
    requested = explicit ? integer('context-size', context_size) : DEFAULT_CONTEXT
    raise ArgumentError, 'context-size must be positive' unless requested.positive?
    raise ArgumentError, 'draft must be a file, enabled or disabled' unless [nil, true, false].include?(draft) || draft.is_a?(String)
    raise ArgumentError, 'vision must be enabled or disabled' unless [nil, true, false].include?(vision)
    model, draft, mmproj = Models.resolve(model, draft, vision, mmproj)
    gpu_index = integer('gpu', gpu) if gpu
    raise ArgumentError, 'GPU index must be nonnegative' if gpu_index&.negative?
    raise ArgumentError, 'draft file not found' if draft && !File.file?(draft)
    raise ArgumentError, 'mmproj file not found' if mmproj && !File.file?(mmproj)
    raise ArgumentError, 'langfix must be enabled or disabled' unless [true, false].include?(langfix)
    raise ArgumentError, 'progress-report must be enabled or disabled' unless [true, false].include?(progress_report)
    raise ArgumentError, "reasoning must be one of #{Sampling.allowed_efforts('qwen4exp').join(', ')}" unless Sampling.allowed_efforts('qwen4exp').include?(reasoning)
    @max_output_tokens = integer('max-output-tokens', max_output_tokens) if max_output_tokens
    raise ArgumentError, 'max-output-tokens must be positive' if @max_output_tokens && !@max_output_tokens.positive?
    @default_seed = integer('seed', seed) if seed
    @parallel = integer('parallel', parallel)
    raise ArgumentError, 'parallel must be positive' unless @parallel.positive?
    gpu_sessions = integer('gpu-sessions', gpu_sessions) if gpu_sessions
    raise ArgumentError, 'gpu-sessions must be positive' if gpu_sessions && !gpu_sessions.positive?
    raise ArgumentError, 'a looped adapter allows one of the --gpu-sessions' if looped && gpu_sessions.to_i > 1
    warn 'warning: --cache-sessions is deprecated and has no effect; --cache-size limits the prompt cache' if cache_sessions
    storage = cache_storage.to_sym
    raise ArgumentError, 'cache-storage must be file or ram' unless %i[file ram].include?(storage)
    budget = integer('cache-size', cache_size)
    raise ArgumentError, 'cache-size must be nonnegative' if budget.negative?
    rope_options = {}
    rope_options[:rope_scaling_type] = rope_scaling.to_s.downcase if rope_scaling
    rope_options[:rope_scale] = float('rope-scale', rope_scale) if rope_scale
    rope_options[:rope_freq_base] = float('rope-freq-base', rope_freq_base) if rope_freq_base
    rope_options[:rope_freq_scale] = float('rope-freq-scale', rope_freq_scale) if rope_freq_scale
    rope_options[:yarn_orig_ctx] = integer('yarn-orig-ctx', yarn_orig_ctx) if yarn_orig_ctx
    rope_options[:yarn_ext_factor] = float('yarn-ext-factor', yarn_ext_factor) if yarn_ext_factor
    rope_options[:yarn_attn_factor] = float('yarn-attn-factor', yarn_attn_factor) if yarn_attn_factor
    rope_options[:yarn_beta_slow] = float('yarn-beta-slow', yarn_beta_slow) if yarn_beta_slow
    rope_options[:yarn_beta_fast] = float('yarn-beta-fast', yarn_beta_fast) if yarn_beta_fast
    Support.validate_rope_options(rope_options)
    @sampling_options = {temperature: temperature, reasoning_temperature: reasoning_temperature, top_p: top_p, min_p: min_p,
                         presence_penalty: presence_penalty, repetition_penalty: repetition_penalty}
                        .compact.transform_values { |v| Float(v) }
    @sampling_options[:top_k] = integer('top-k', top_k) if top_k
    @reasoning = reasoning
    @defaults = Sampling.new(reasoning: reasoning, draft: draft, architecture: 'qwen4exp', **@sampling_options)
    @model = GGUF.new(model)
    requested = [requested, @model.metadata.fetch('qwen4exp.context_length', requested)].min unless explicit
    Generation.validate_model(@model, requested)
    @model_id = model_id || @model.metadata.fetch('general.name', File.basename(model, '.gguf'))
    @draft = draft
    @vocab = Vocab.open(model)
    @end_thinking = Vocab.tokens(@vocab, '</think>').fetch(0)
    specials = Vocab.specials(@vocab)
    @special_sizes = specials.to_h { |id, text, _| [id, text.bytesize] }
    # Longest first, the order in which llama.cpp matches them.
    @specials = Chat.index_specials(specials.sort_by { |_, text, _| -text.bytesize })
    @tool_start, @tool_end, @turn_end = %w[<tool_call> </tool_call> <|im_end|>].map { |s| Vocab.tokens(@vocab,s).fetch(0) }
    if mmproj
      image_token = Vocab.tokens(@vocab, '<|image_pad|>').fetch(0)
      raise ArgumentError, 'unsupported image token ID' unless image_token == Images::TOKEN
      @images = Images.new(mmproj,@vocab,@model.metadata.fetch('qwen4exp.embedding_length'))
    end
    build = plan_memory(gpu_index, requested, explicit, looped, langfix, rope_options)
    @context_size = build.capacity
    @cache = PromptCache.new(@model,@vocab,@context_size,draft:draft,looped:looped,langfix:langfix,gpu_index:gpu_index,
                             ram_mib:budget,storage:storage,images:@images,gpu_sessions:gpu_sessions,build:build,rope_options:rope_options)
    @cache.allocate(@defaults)
    if @images && (room = @cache.room_for_images) < @images.gpu_bytes
      @vision_off = "images are off: the image encoder needs #{@images.gpu_bytes / 2**20} MiB of GPU memory and " \
                    "#{room / 2**20} MiB are free"
      warn "warning: #{@vision_off}"
      @cache.disable_images
      @images.close
      @images = nil
    end
    @progress_report = progress_report
    @rope_options = rope_options
  end

  DEFAULT_CONTEXT = 262_144

  # The graphs that fit (PromptCache.plan), with a warning when the context is
  # smaller than the default.
  def plan_memory(gpu_index, requested, explicit, looped, langfix, rope_options)
    adapter = Weights.loop_adapter(looped) if looped
    available = Compute.vram_available(gpu_index)
    build = PromptCache.plan(requested, explicit: explicit, available: available, hint: @draft ? ' (or pass --disable-draft)' : '') do |capacity|
      PromptCache.build(@model, @draft, capacity, langfix: langfix, looped: adapter, rope_options: rope_options)
    end
    if build.capacity < requested
      warn "warning: the context is #{build.capacity} tokens, not #{requested}, to fit in GPU memory (#{available / 2**20} MiB free)"
    end
    build
  end
  private :plan_memory

  # The prompt cache, for the core's session files (POST /slots).
  def prompt_cache = @cache

  def close
    @cache&.close
    @images&.close
    Vocab.close(@vocab) if @vocab
  end

  def properties
    {model_path: File.basename(@model.path),
     modalities: {vision: !!@images, audio: false, video: false},
     chat_template: @model.metadata['tokenizer.chat_template'],
     chat_template_caps: {reasoning_effort_levels: Sampling.caps_efforts('qwen4exp'),
                          reasoning_effort_rejected: Sampling.rejected_efforts('qwen4exp')},
     default_generation_settings: {n_ctx: @context_size, params: {reasoning_effort: @reasoning, seed: @default_seed || -1,
       n_predict: @max_output_tokens || -1, temperature: @defaults.temperature, reasoning_temperature: @defaults.reasoning_temperature,
       top_k: @defaults.top_k, top_p: @defaults.top_p, min_p: @defaults.min_p,
       presence_penalty: @defaults.presence_penalty, repeat_penalty: @defaults.repetition_penalty}}}
  end

  # images: the request's image bytes by index (Images#ids), encoded only
  # if prefill reaches them. text and offset: a chat's rendered prompt, and
  # where its tokens start in it, for the prompt cache.
  Prepared = Struct.new(:ids, :sampling, :conversation, :thinking, :images, :text, :offset) do
    def prompt_tokens = ids.size
  end

  def prepare(request)
    data = request.data
    effort = nil
    if request.chat
      kwargs = data.fetch('chat_template_kwargs', {})
      raise ArgumentError, 'expected a chat_template_kwargs object' unless kwargs.is_a?(Hash)
      if kwargs.key?('enable_thinking') && !([true,false].include?(kwargs['enable_thinking']))
        raise ArgumentError, 'invalid type for "enable_thinking" (expected boolean)'
      end
      levels = Sampling.caps_efforts('qwen4exp')
      rejected = Sampling.rejected_efforts('qwen4exp')
      effort = @reasoning
      effort = kwargs['enable_thinking'] ? Sampling.default_effort('qwen4exp') : 'off' if kwargs.key?('enable_thinking')
      effort = kwargs['reasoning_effort'] if kwargs.key?('reasoning_effort') && !(kwargs.key?('enable_thinking') && kwargs['enable_thinking'] == false)
      if data['reasoning_effort']
        value = data['reasoning_effort']
        raise ArgumentError, 'reasoning_effort must be a string' unless value.is_a?(String)
        if value == 'none' || value == 'off'
          kwargs['enable_thinking'] = false
          if levels.include?(value)
            kwargs['reasoning_effort'] = value
          else
            kwargs.delete('reasoning_effort')
          end
          effort = 'off'
        elsif !value.empty?
          if rejected.include?(value)
            raise ArgumentError, "reasoning_effort \"#{value}\" is not supported by the chat template, supported levels: #{levels.join(', ')}"
          end
          kwargs['reasoning_effort'] = value
          effort = kwargs.key?('enable_thinking') && kwargs['enable_thinking'] == false ? 'off' : value
        end
      end
      if kwargs.key?('reasoning_effort') && !(kwargs.key?('enable_thinking') && kwargs['enable_thinking'] == false)
        allowed = Sampling.efforts('qwen4exp')
        unless allowed.include?(kwargs['reasoning_effort'])
          raise ArgumentError, "reasoning_effort \"#{kwargs['reasoning_effort']}\" is not supported by the chat template, supported levels: #{allowed.join(', ')}"
        end
      end
      if kwargs.key?('enable_thinking')
        if kwargs['enable_thinking'] == true && kwargs['reasoning_effort'] == 'off'
          raise ArgumentError, 'Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.'
        elsif kwargs['enable_thinking'] == false && kwargs.key?('reasoning_effort') && kwargs['reasoning_effort'] != 'off'
          raise ArgumentError, "Conflicting thinking settings: enable_thinking=false with reasoning_effort=#{kwargs['reasoning_effort']}."
        end
      end
    end
    sampling = Sampling.new(reasoning: effort, draft: @draft, architecture: 'qwen4exp', **@sampling_options.merge(request.sampling))
    conversation = Chat.new(data['messages'], data.fetch('tools',[]), data.fetch('tool_choice','auto')) if request.chat
    text = request.chat ? conversation.prompt(sampling) : data['prompt']
    raise ArgumentError, 'expected a nonempty text prompt' unless text.is_a?(String) && !text.empty?
    return Prepared.new(Vocab.tokens(@vocab, text), sampling, nil, false, {}) unless request.chat
    # Only what follows the beginning of an earlier prompt needs tokenizing.
    known, size = request.reuse ? @cache.known_tokens(text) : [[], 0]
    ids = known + Chat.tokens(@vocab, @specials, text, start: size)
    limit = ids.index(Images::TOKEN) unless conversation.images.empty?
    ids, images = with_images(ids, conversation.images)
    offset = Chat::Offsets.new(@vocab, @specials, @special_sizes, text, ids, known: known.size, size: size, limit: limit)
    Prepared.new(ids, sampling, conversation, effort != 'off', images, text, offset)
  end

  # Reasoning runs until </think>; a <tool_call> block in the answer becomes
  # a function call when the request has tools.
  def complete(prepared, request, limit, timings)
    ids, conversation, thinking = prepared.ids, prepared.conversation, prepared.thinking
    stops = request.stops
    field = thinking ? :reasoning_content : :content
    emit = proc { |s| yield field,s }
    output = Citri::OpenAI::Output.new(stops, &emit)
    call_bytes = nil
    calls = 0
    decode_start_time = nil
    decode_last_report_time = nil
    decode_last_report_n = 0
    if @progress_report
      previous = timings.on_progress
      timings.on_progress = lambda do |fields|
        previous&.call(fields)
        report_progress(fields)
        decode_start_time = clock if fields[:processed] == fields[:total]
      end
    end
    reason = with_images_of(prepared) { catch(:stop) do
      @cache.generate(ids, limit, sampling: prepared.sampling, seed: request.seed, reuse: request.reuse,
                      system_end: system_end(prepared),
                      text: prepared.text, offset: prepared.offset, timings: timings) do |id|
        timings.record_token
        if @progress_report
          now = clock
          decode_start_time ||= now
          interval = decode_last_report_time ? now - decode_last_report_time : now - decode_start_time
          if interval >= 3000.0
            stats = timings.to_h
            window_ms = decode_last_report_time ? now - decode_last_report_time : now - decode_start_time
            window_steps = decode_last_report_time ? timings.predicted_n - decode_last_report_n : timings.predicted_n
            tg_3s = window_ms.positive? ? 1000.0 * window_steps / window_ms : 0.0
            warn format("n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s", timings.predicted_n, stats[:predicted_per_second], tg_3s)
            decode_last_report_time = now
            decode_last_report_n = timings.predicted_n
          end
        end
        if call_bytes && id == @tool_end
          body = call_bytes.force_encoding('UTF-8').scrub
          if (call = conversation.parse_call(body))
            yield :tool_calls, [call.merge(index: calls)]
            calls += 1
          else
            throw :stop, 'stop' unless output.write("<tool_call>#{body}</tool_call>")
          end
          call_bytes = nil
        elsif call_bytes
          call_bytes << Vocab.piece(@vocab,id)
        elsif id == @tool_start && !thinking && conversation && !conversation.tools.empty?
          output.finish
          output = Citri::OpenAI::Output.new(stops, &emit)
          call_bytes = +''.b
        elsif thinking && id == @end_thinking
          output.finish
          field = :content
          thinking = false
          output = Citri::OpenAI::Output.new(stops, &emit)
        else
          throw :stop, 'stop' unless output.write(Vocab.piece(@vocab,id))
        end
      end
      throw :stop, 'stop' if call_bytes && !output.write('<tool_call>'.b + call_bytes)
      output.finish
      if timings.predicted_n == limit
        'length'
      elsif calls.positive?
        'tool_calls'
      else
        'stop'
      end
    end }
    if @progress_report && timings.predicted_n > 0
      now = clock
      decode_start_time ||= now
      decode_ms = now - decode_start_time
      tg = decode_ms.positive? ? 1000.0 * [timings.predicted_n - 1, 0].max / decode_ms : 0.0
      window_ms = decode_last_report_time ? now - decode_last_report_time : decode_ms
      window_steps = decode_last_report_time ? timings.predicted_n - decode_last_report_n : timings.predicted_n
      tg_3s = window_ms.positive? ? 1000.0 * window_steps / window_ms : 0.0
      warn format("n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s", timings.predicted_n, tg, tg_3s)
    end
    reason
  end

  private

  # The tokens up to the end of the system messages that a chat starts with:
  # that of the template, with the effort and the tools, and the client's.
  # Only the template's <|im_end|> is that token, not one in a message.
  def system_end(prepared)
    return unless prepared.conversation
    prepared.ids.each_index.lazy.select { |i| prepared.ids[i] == @turn_end }.first(prepared.conversation.system_turns).last&.succ
  end

  def integer(name, value)
    value.is_a?(Integer) ? value : Integer(value, 10)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be an integer"
  end

  def float(name, value)
    value.is_a?(Numeric) ? Float(value) : Float(value)
  rescue ArgumentError, TypeError
    raise ArgumentError, "#{name} must be a number"
  end

  def clock = Process.clock_gettime(Process::CLOCK_MONOTONIC, :float_millisecond)

  def report_progress(fields)
    fresh = fields[:processed] - fields[:cache]
    return unless fresh.positive?
    total = fields[:total]
    progress = total.positive? ? fields[:processed].to_f / total : 0.0
    seconds = fields[:time_ms] / 1000.0
    tokens_per_second = fields[:time_ms].positive? ? 1000.0 * fresh / fields[:time_ms] : 0.0
    warn format("prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second",
                fresh, progress, seconds, tokens_per_second)
  end

  # Each <|image_pad|> of an image part becomes that image's tokens.
  # Returns the IDs with each image's tokens in place of its marker, and the
  # images' bytes by index. Images are only tokenized here; the prompt cache
  # encodes those that prefill reaches.
  def with_images(ids, images)
    return [ids, {}] if images.empty?
    raise ArgumentError, @vision_off || 'images need a server started with --mmproj' unless @images
    raise ArgumentError, 'image markers do not match the images' unless ids.count(Images::TOKEN) == images.size
    pending = {}
    expanded = images.map do |bytes|
      index, tokens = @images.ids(bytes)
      pending[index] = bytes
      tokens
    end
    [ids.flat_map { |id| id == Images::TOKEN ? expanded.shift : id }, pending]
  end

  def with_images_of(prepared, &generation)
    return yield unless @images
    @images.with(prepared.images, &generation)
  end

  # Wrap the OpenAI stream response so progress-report stderr lines and SSE
  # return_progress can both be emitted.
  def stream_response(base, chat, include_usage, live_timings, generate, progress, report)
    body = proc do |stream|
      queue = Queue.new
      gone = false
      writer = Thread.new do
        while (data = queue.pop(timeout: Citri::OpenAI::KEEPALIVE_SECONDS) || ": keepalive\n\n") != :end
          stream.write(data)
        end
      rescue SystemCallError, IOError
        gone = true
      end
      write = lambda do |data|
        raise Citri::Cancelled if gone
        queue << data
      end
      send_event = ->(obj) { write.call("data: #{JSON.generate(obj)}\n\n") }
      chunk = lambda do |field, value, finish, stats = nil|
        choice = chat ? {delta: field ? {field=>value} : {}} : {text: value || ''}
        event = base.merge(choices: [choice.merge(index: 0, finish_reason: finish)])
        event[:timings] = stats if stats
        send_event.call(event)
      end
      chunk.call(:role, 'assistant', nil) if chat
      previous = progress.on_progress
      progress.on_progress = lambda do |fields|
        previous&.call(fields)
        raise Citri::Cancelled if gone
        if report
          choice = chat ? {delta: {}} : {text: ''}
          send_event.call(base.merge(choices: [choice.merge(index: 0, finish_reason: nil)], prompt_progress: fields))
        end
      end
      begin
        reason, usage, stats = generate.call { |field,value| chunk.call(field, value, nil, live_timings && live_timings.to_h) }
      rescue Citri::Cancelled
        raise
      rescue StandardError => e
        warn "citri: #{e.full_message}"
        send_event.call(error: {type: 'server_error', message: 'Inference failed'})
        write.call("data: [DONE]\n\n")
        next
      end
      chunk.call(nil,nil,reason,stats)
      send_event.call(base.merge(choices: [], usage: usage, timings: stats)) if include_usage
      write.call("data: [DONE]\n\n")
    rescue Citri::Cancelled
      # The client closed the stream.
    ensure
      queue&.push(:end)
      writer&.join
      stream.close rescue nil
    end
    [200, {'content-type' => 'text/event-stream', 'cache-control' => 'no-cache'}, body]
  end
end
