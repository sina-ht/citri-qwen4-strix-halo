require 'digest'
require_relative 'base'
require_relative 'support'
require_relative 'core'
require_relative 'generation'

class Citri::Engine::Qwen4::StrixHalo
  # The Qwen4 verifier as the resident sequence, with the DFlash2 drafter's
  # sliding window when there is one. Sessions, parking and checkpoints are
  # the core's.
  class PromptCache < Citri::PromptCache
    # The graphs of a capacity: the verifier's and the drafter's.
    Build = Struct.new(:capacity, :graphs, :draft, :batch) do
      # The device memory that they take, with one session.
      def bytes = Qwen4Verifier.bytes(graphs)+(draft&.arena_bytes || 0)
    end

    def self.build(model, draft, capacity, langfix: false, looped: nil, rope_options: nil)
      batch = Qwen4.prefill_batch(capacity, verifier: !!draft, model: model, capacity: capacity, looped: looped)
      drafter = DraftGraph.new(draft,8,target:model) if draft
      # Record the long-prompt schedules once; the same graphs accept short tails.
      graphs = Qwen4Verifier.graphs(model,capacity,langfix:langfix,taps:drafter ? drafter.taps : [],batch:batch,
                                    ordinary:!drafter,looped:looped,device_features:true,cached_tails:true,
                                    rope_options:rope_options)
      Build.new(capacity,graphs,drafter,batch)
    end

    # Memory left free when the context size or the number of sessions is
    # chosen here: the driver's and this process's allocations beside the
    # arenas, and some room for other processes.
    MARGIN = 100 * 2**20
    # Chosen context sizes are multiples of this, and at least this.
    STEP = 4096

    # The graphs of the requested context, or of the largest that fits. An
    # explicit size gets no margin and is never reduced. Raises when nothing
    # fits. The block builds the graphs of a capacity.
    def self.plan(requested, explicit:, available:, hint: '', &build)
      limit = explicit ? available : available-MARGIN
      top = build.call(requested)
      return top if top.bytes <= limit
      largest = largest_fit(requested,top,limit,&build)
      mib = ->(bytes) { bytes / 2**20 }
      if explicit
        detail = largest ? "up to #{largest.capacity} tokens fit" : 'no context fits'
        raise "GPU memory is full: a context of #{requested} tokens needs #{mib.(top.bytes)} MiB and " \
              "#{mib.(available)} MiB are free; #{detail}#{hint}"
      end
      largest or raise "GPU memory is full: #{mib.(available)} MiB are free, too little for a context of #{STEP} tokens#{hint}"
    end

    # The largest multiple of STEP below requested whose graphs fit in limit
    # bytes: first where the line through the sizes at STEP and at requested
    # (top) meets the limit, then down a step at a time.
    def self.largest_fit(requested, top, limit)
      return if requested <= STEP
      low = yield STEP
      return if low.bytes > limit
      per_token = (top.bytes-low.bytes).fdiv(requested-STEP)
      capacity = STEP + ((limit-low.bytes)/per_token).floor
      capacity = (capacity/STEP*STEP).clamp(STEP,(requested-1)/STEP*STEP)
      while capacity > STEP
        candidate = yield capacity
        return candidate if candidate.bytes <= limit
        capacity -= STEP
      end
      low
    end

    # build: graphs (from build) for the first bind.
    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, ram_mib: 1024,
                   storage: :ram, images: nil, gpu_sessions: nil, build: nil, rope_options: nil)
      super(capacity, ram_mib: ram_mib, storage: storage)
      @images = images
      @gpu_sessions = gpu_sessions
      @build = build
      @resident_sessions = 1
      @looped = Weights.loop_adapter(looped) if looped
      @looped_name = looped
      @langfix = langfix
      @rope_options = rope_options || {}
      Support.validate_rope_options(@rope_options)
      @model, @vocab, @draft, @gpu_index = model, vocab, draft, gpu_index
      @batch = nil
      @planned = false
    end

    # The sessions whose K/V the GPU holds, known once the graphs are open.
    attr_reader :resident_sessions

    # What a saved session (Citri::PromptCache#save_session) depends on: the
    # model files, by name, size and a digest of their first 4 MiB (the
    # metadata and the tensor layout), the options that change the state's
    # layout, and the state's size.
    def fingerprint
      @files ||= [@model.path, @draft].compact.map do |path|
        "#{File.basename(path)} #{File.size(path)} #{Digest::SHA256.hexdigest(File.binread(path, 4 << 20))}"
      end
      (['Qwen4/StrixHalo'] + @files +
        [("looped #{@looped_name}" if @looped), ('langfix' if @langfix),
         ("rope #{@rope_options.inspect}" unless @rope_options.empty?),
         ("batch #{@batch}" if @batch)].compact +
        ["state #{state_bytes}"]).join('; ')
    end

    # Allocates the device state, so that a context the card cannot hold fails
    # before the first request.
    def allocate(sampling) = bind(prepare_sampling(sampling, []), 0)

    # The VRAM that the image encoder could have, moving the session's K/V out.
    def room_for_images = Compute.vram_available(@gpu_index) + (movable_region&.bytes || 0)

    # Without images (when the image encoder cannot fit).
    def disable_images
      @images = nil
      @target.images = nil if @target
    end

    private

    def prepare_sampling(sampling, ids) = sampling.for_generation(@vocab, ids)
    def begin_prompt
      @drafter&.flush_injection
      @encode_images = !!@images
    end

    def release_device
      @lifetime&.close
      @lifetime = nil
    end

    def kv_region = @target&.kv_region
    # The K/V region if its memory can go to the image encoder: with one
    # session.
    def movable_region = (kv_region if @resident_sessions == 1 && kv_region && !kv_region.released?)

    # The sessions that the GPU holds: as many as asked, or as fit beside the
    # image encoder. arenas: the bytes that the graphs take, with one session.
    # staging_peak: the mapped arena buffers held while the graphs upload, which
    # on Strix Halo's integrated GPU also occupy the device-local heap.
    # max_slot_bytes: the largest per-graph slot, since KVRegion allocates one
    # sparse region per graph and Vulkan caps each allocation.
    def plan_sessions(arenas, session, staging_peak: 0, max_slot_bytes: session)
      return @resident_sessions if @planned
      @planned = true
      if @looped
        raise ArgumentError, 'a looped adapter allows one of the --gpu-sessions' if @gpu_sessions && @gpu_sessions > 1
        @resident_sessions = @gpu_sessions || 1
        return @resident_sessions
      end
      room = Compute.vram_available(@gpu_index) - arenas - (@images&.gpu_bytes || 0) - staging_peak
      max_alloc = Compute.max_allocation_size(@gpu_index)
      max_slots = max_alloc.positive? ? [max_alloc / max_slot_bytes, 1].max : 1
      most = [[room/session, max_slots].min, 1].max
      if @gpu_sessions && @gpu_sessions > most
        raise ArgumentError, "GPU memory is full: #{most} of the #{@gpu_sessions} --gpu-sessions fit, at #{session / 2**20} MiB each"
      end
      @resident_sessions = @gpu_sessions || [[(room-MARGIN)/session, 1].max, max_slots].min
    end

    def bind(sampling,_prompt_tokens,slot: 0)
      # What follows needs the session's K/V back first.
      restore_text(nil)
      open_graphs unless @target
      @target.use(slot)
      @target.sampling = sampling
    end

    def open_graphs
      # The new graphs allocate their memory anew, so the encoder gives it up.
      @images&.close_gpu
      release_graph
      @lifetime = Compute::Lifetime.new
      build = @build || self.class.build(@model,@draft,@capacity,langfix:@langfix,looped:@looped,rope_options:@rope_options)
      @build = nil
      @batch = build.batch
      draft = build.draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,batch:build.batch,looped:@looped,graphs:build.graphs,
                         lifetime:@lifetime,
                         kv_slots:->(bytes,session) {
                           staging_peak = build.graphs.map(&:arena_bytes).max + (draft&.arena_bytes || 0)
                           max_slot_bytes = build.graphs.map { |g| g.session_ranges.sum(&:last)*4 }.max || session
                           plan_sessions(bytes+(draft&.arena_bytes || 0),session,
                                         staging_peak:staging_peak,max_slot_bytes:max_slot_bytes)
                         }) do |target|
        @target = target
        target.images = @images if @images
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime,
                   kv_region:(target.kv_region if @resident_sessions > 1)) { |handle| @drafter = handle }
      end
      # The upload clears the state of the first one.
      (1...@resident_sessions).each { |other| @target.rewind(0,nil,slot:other) }
      @target.use(0)
      if @images
        @vram = VRAMCounter.new(Compute.pci_address(@target.context))
        @images.gpu_address = @vram.address
        @images.gate = method(:make_room)
      end
    end

    # Before the image encoder opens on the GPU (Images#gate): leaves bytes of
    # VRAM free, moving the session's K/V to host memory (as parking does) and
    # freeing its region when needed. Refuses the image when it cannot.
    def make_room(bytes)
      available = Compute.vram_available(@gpu_index)
      return if available >= bytes
      region = movable_region
      unless region && available + region.bytes >= bytes
        message = "GPU memory is full: an image needs #{bytes / 2**20} MiB and #{available / 2**20} MiB are free"
        warn "error: refusing an image: #{message}"
        raise ArgumentError, message
      end
      warn "moving the session's K/V out of GPU memory for the image encoder"
      tokens = @target.position
      kv = []
      @target.transfer_kv(tokens, kv) if tokens.positive?
      used = @vram.used
      region.release
      @swapped = [tokens, kv]
      @vram.wait { |now| now <= used - region.bytes + VRAMCounter::SLACK }
      @before_encoder = @vram.used
    end

    # Before the text model runs again: the encoder closes, the K/V region
    # gets memory back and the session's K/V returns to it.
    def restore_text(timings)
      return unless @swapped
      work = lambda do
        @images&.close_gpu
        @vram.wait { |now| now <= @before_encoder + VRAMCounter::SLACK }
        kv_region.acquire
        tokens, kv = @swapped
        @target.transfer_kv(tokens, kv, tokens) if tokens.positive?
        @swapped = nil
        warn "restored the session's K/V"
      end
      timings ? timings.excluded(&work) : work.call
    end

    # Prefills ids[pos...stop], injecting the drafter's features.
    def prefill_segment(ids, pos, stop, timings, slot: 0)
      @target.use(slot)
      # The images prefill will reach, encoded before it starts. Encoding is
      # neither prefill nor decode.
      if @encode_images
        @encode_images = false
        timings ? timings.excluded { @images.encode(ids, pos) } : @images.encode(ids, pos)
      end
      restore_text(timings)
      if @drafter && stop-pos > 2048
        # Everything before this suffix falls out of the drafter's sliding window.
        @drafter.rewind(nil)
      end
      @target.prefill(ids.slice(pos,stop-pos)) do |first,n|
        begin
          timings&.advance_prompt(n)
        rescue Cancelled
          # The drafter may have skipped the prefix of this batch in
          # anticipation of a sliding window that will never arrive.
          if @drafter
            @target.rewind(0,nil)
            @drafter.rewind(nil)
            self.checkpoints = {}
          end
          raise
        end
        if @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        take_turns
      end
    end

    # Lets another request use the GPU, and goes on in the slot that this one
    # has then.
    def take_turns = @target.use(yield_generation)

    # Steps the last prompt token and decodes up to limit tokens.
    def decode(ids, boundary, limit, sampling, seed, timings, slot: 0, &emit)
      @target.use(slot)
      @target.sampling = sampling
      restore_text(timings)
      rng = Random.new(seed)
      @target.langfix_phase = phase = LangFixPhase.new(@vocab,ids) if @langfix
      # Another request's phase is another.
      between = lambda do
        take_turns
        @target.langfix_phase = phase if phase
      end
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      @drafter&.inject(boundary,1,defer:true)
      timings&.finish_prompt
      if @drafter
        adaptive = sampling.greedy_throughout? && Support.dflash2_adaptive_default?(@model, ids.size) ? DFlash2::AdaptiveWindow.new : nil
        _,_,drafted,accepted, = DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,8,sampling,rng,
                                               Random.new(seed ^ 0x85ebca6b),0.35,adaptive,between:between,&emit)
        timings&.record_drafts(drafted,accepted)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          next unless i+1 < limit
          token = sampling.sample(@target.step(token),rng)
          between.call
        end
      end
    end
  end
end
