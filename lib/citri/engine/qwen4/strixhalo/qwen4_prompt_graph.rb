require_relative 'base'
require_relative 'qwen4'

class Citri::Engine::Qwen4::StrixHalo
  # Long-prompt groups share working memory among consecutive layers. A
  # speculative group also exposes one layer's features to the draft model.
  class Qwen4PromptGraph < Qwen4
    LOOP_MIXERS = [15,19,23,27].freeze

    # RADV exposes a 32-bit storage buffer range. Larger context allocations
    # may require fewer layers in an arena, even with compact weights.
    def self.groups(model, layers, capacity, batch, taps: nil, looped: nil, **options)
      if looped && (layers.to_a != (0...40).to_a ||
          model.metadata.values_at('qwen4exp.embedding_length','qwen4exp.hyper_connection.count','qwen4exp.expert_count') != [2048,4,256])
        raise ArgumentError, '--looped requires the 40-layer, four-stream Qwen4-35B-A3B'
      end
      options[:taps] = taps if taps
      options[:adapter] = looped if looped
      sections = looped ? [[0...12,1],[12...28,3],[28...40,1]] : [[layers,1]]
      groups = []
      sections.each do |section,visits|
        slices = []
        section.each do |layer|
          if slices.empty? || slices.last.size == 8 || (looped && LOOP_MIXERS.include?(layer)) ||
             (taps&.include?(layer) && slices.last.any? { |i| taps.include?(i) })
            slices << []
          end
          slices.last << layer
        end
        anchor = groups.last
        slices = slices.flat_map { |slice| build_slice(model,slice,capacity,batch,options,visits) }
        slices.transpose.each_with_index do |pass,i|
          if i.positive?
            # The entry uses the prelude output. All four mixers read the previous pass's exit.
            pass.each { |g| g.reference = groups.last }
            pass.first.reference = anchor
          end
          groups.concat(pass)
        end
      end
      bytes = groups.map(&:scratch_bytes).compact.max
      groups.each { |g| g.workspace_bytes = bytes } if bytes
      groups
    end

    def self.build_slice(model,slice,capacity,batch,options,visits)
      copies = []
      split = (slice.size+1)/2
      begin
        visits.times do |pass|
          # Later visits share weights and reserve their state after the previous visit.
          args = options
          if pass.positive?
            args = options.merge(pass:pass,owner:copies.first,start:copies.last.arena_bytes/4)
            args[:taps] = [] if options[:taps]
          end
          graph = new(model,slice,capacity,batch:batch,checkpoints:false,**args)
          break if graph.arena_bytes > 0xffff_ffff
          if graph.ple_input && graph.ple_input >> 30 == 1
            i = slice.index { |layer| model.metadata.fetch('qwen4exp.ple.layers').include?(layer) }
            if i && i.positive?
              split = i
              break
            end
          end
          copies << graph
        end
        if copies.size == visits
          copies.first.storage_bytes = copies.last.arena_bytes if visits > 1
          return [copies]
        end
      rescue RangeError => e
        raise unless e.message == 'temporary layout exceeds uint32' && slice.size > 1
      end
      raise RangeError, 'one layer exceeds the arena limit' if slice.size == 1
      [slice.take(split),slice.drop(split)].flat_map { |half| build_slice(model,half,capacity,batch,options,visits) }
    end

    # Coalesced tails merge the aligned bulk chunks into one matrix-width
    # batch, leaving only the short remainder as a partial-window tail.
    # Widths whose coalesced kernels lose to the progressive chunks stay on
    # the old decomposition; divisible-128 widths already run as one chunk.
    COALESCE_WIDTHS = [32,64,96,160,192,224,352,416,448,480,608,672,704,736,4064].freeze
    def self.coalesce_width?(width)
      width % 128 == 0 || COALESCE_WIDTHS.include?(width)
    end

    def self.coalesced_widths(batch, tokens)
      return [] unless tokens
      remainder = tokens % batch
      return [] unless remainder >= 32
      aligned = remainder - remainder%32
      short = remainder%32
      return [] unless aligned > 1 && aligned < batch && coalesce_width?(aligned)
      widths = [aligned]
      widths << short if short > 1 && short < batch
      widths
    end

    # Record a full-size matrix schedule for the aligned part of a known
    # remainder. The final short schedule consumes real tokens only.
    # Qwen4PromptGraph keeps coalesce false, preserving Qwen4 progressive tails.
    def self.tail_modes(batch, tokens=nil, dynamic: false, cached: false, coalesce: false)
      return cached_tail_modes(batch,tokens,dynamic,coalesce) if cached
      # A cached graph outlives its first prompt. Keep progressive tiles for
      # the cached widths so later remainders do not fall back to width 1.
      unless dynamic
        return fixed_tail_modes(batch) if CACHED_PROGRESSIVE.key?(batch)
      end
      widths = coalesce ? coalesced_widths(batch,tokens) : []
      if widths.empty?
        bulk = tokens ? (tokens%batch)/128*128 : (batch >= 1024 ? 512 : 0)
        short = tokens ? tokens%batch%32 : 0
        modes = [bulk,64,32,short].select { |width| width>1 && width<batch }.map { |width| [width,Compute::Mode.prefill(width)] }
      else
        modes = widths.map { |width| [width,Compute::Mode.prefill(width)] }
      end
      return modes unless batch == 4096 && tokens
      (modes + [[batch-128,Compute::Mode.prefill(batch-128)],[1024,Compute::Mode.prefill(1024)],[256,Compute::Mode.prefill(256)]])
        .uniq(&:first).sort_by { |width,_| -width }
    end

    # A cached graph must handle later remainders, so keep progressive tiles
    # for arbitrary widths and add the first prompt's dynamic remainder widths.
    CACHED_PROGRESSIVE = {
      32 => [16,8,4,2],
      64 => [32,16,8,4,2],
      128 => [64,32,16,8,4,2],
      256 => [128,64,32,16,8,4,2],
      512 => [256,128,64,32,16,8,4,2],
      768 => [512,256,128,64,32,16,8,4,2],
      4096 => [2048,1024,512,256,128,64,32,16,8,4,2],
      8192 => [4096,2048,1024,512,256,128,64,32,16,8,4,2]
    }.freeze

    def self.fixed_tail_modes(batch)
      CACHED_PROGRESSIVE.fetch(batch).sort.reverse.map { |width| [width,Compute::Mode.prefill(width)] }
    end

    def self.cached_tail_modes(batch, tokens, dynamic, coalesce)
      return tail_modes(batch,tokens,dynamic:dynamic,coalesce:coalesce) unless CACHED_PROGRESSIVE.key?(batch)
      widths = CACHED_PROGRESSIVE.fetch(batch).dup
      return fixed_tail_modes(batch) unless dynamic
      extra = coalesce ? coalesced_widths(batch,tokens) : []
      if extra.empty?
        bulk = tokens ? (tokens%batch)/128*128 : 0
        short = tokens ? tokens%batch%32 : 0
        extra << bulk if bulk > 1 && bulk < batch
        extra << 64 if 64 > 1 && 64 < batch
        extra << 32 if 32 > 1 && 32 < batch
        extra << short if short > 1 && short < batch
      end
      widths.concat(extra).uniq.sort.reverse.map { |width| [width,Compute::Mode.prefill(width)] }
    end

    attr_writer :reference
    attr_reader :scratch_bytes, :tail_modes

    def initialize(model,layers,capacity,batch:,prompt_tokens:nil,adapter:nil,pass:0,dynamic_tails:false,cached_tails:false,**options)
      @tail_modes = self.class.tail_modes(batch,prompt_tokens,dynamic:dynamic_tails,cached:cached_tails)
      @dynamic_tails = dynamic_tails
      @shared_scratch = batch >= 1024 && !layers.empty?
      @retain_output = adapter && (layers.last == 11 || (layers.last == 27 && pass < 2))
      if pass.positive?
        @bridge = 'workspace_entry' if layers.first == 12
        @bridge = "mixer.#{layers.first}" if LOOP_MIXERS.include?(layers.first)
      end
      super(model,layers,capacity,batch:batch,**options)
      prepare_loop_bridge(adapter,pass) if @bridge
      @workspace_bytes = @scratch_bytes if @shared_scratch
    end

    private

    def prepare_loop_bridge(adapter,pass)
      entry = @bridge == 'workspace_entry'
      @bridge_data = {}
      load = lambda do |name|
        data = adapter.fetch(name)
        addr = reserve(data.bytesize/4)
        @bridge_data[addr] = data
        addr
      end
      @ref_row = reserve(@batch*8192)
      temp = [reserve(@batch*(entry ? 16384 : 8192)),reserve(@batch*128),reserve(@batch*8192)]
      norm_s = load.call(entry ? 'workspace_entry.norm_s.weight' : "#{@bridge}.norm.weight")
      norm_a = entry ? load.call('workspace_entry.norm_a.weight') : 0
      matrices = entry ? %w[entry_a_t entry_b_t] : %w[mix_a_t mix_b_t]
      gates = entry ? %w[gs_tanh gm_tanh] : %w[one_plus_dkappa_tanh gamma_tanh]
      @bridge_args = [entry ? 1 : 0,@input,@ref_row,*temp,norm_s,norm_a,
                      *matrices.map { |n| load.call("#{@bridge}.#{n}") },
                      *gates.map { |n| load.call("pass.#{pass}.#{@bridge}.#{n}") }]
      @bridge_kernel = prompt_kernel('qwen4_loop')
    end

    def record_input_transform(ctx,width)
      return unless @bridge
      Compute.link(ctx,@reference.ctx,@ref_row*4,@reference.output*4,width*8192*4)
      # Normalize four streams, project 8192 (or 16384) → 128 → 8192,
      # then apply the per-stream RMS match and learned residual gates.
      [4,8,512,4].each_with_index do |groups,phase|
        args = [phase,*@bridge_args].pack('L*').ljust(64, "\0")
        Compute.record_grid(ctx,@bridge_kernel,args,groups,width,1)
      end
    end

    def build_tail_schedules
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tails = {}
      @tail_modes.each do |width,mode|
        @batch = width
        @expert_order = nil
        yield
        mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
        @tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end

    def relocate_extra_schedules(resolve)
      [@tails, @full_tails].compact.each do |schedules|
        schedules.each_value do |schedule|
          schedule[2] = schedule[2].unpack('L*').map(&resolve).pack('L*')
          schedule.last.each { |op| op[1] = op[1].unpack('L*').map(&resolve).pack('L*') }
        end
      end
    end

    def upload_extra_parameters(arena)
      super
      @bridge_data&.each { |addr,data| arena[addr*4,data.bytesize] = data }
      [@tails, @full_tails].compact.each do |schedules|
        schedules.each_value { |_,base,params,_| arena[base*4,params.bytesize] = params }
      end
    end

    def record_extra_schedules(ctx,previous,readback)
      [@tails, @full_tails].compact.each do |schedules|
        schedules.each do |mode,(width,_,_,dispatches)|
          Compute.check(Compute.begin_extra(ctx,mode))
          record_prompt_rows(ctx,previous,width,dispatches)
          record_aux_outputs(ctx,width)
          Compute.output(ctx,@output*4,width*@output_size*4) if readback
          Compute.check(Compute.finish(ctx))
        end
      end
    end

    # Place large, simultaneously live prompt tensors first. Small intermediate
    # rows can occupy gaps between them in different layers of the group.
    def scratch_prefix(name,words)
      @scratch_prefix ||= {}
      if (entry = @scratch_prefix[name])
        raise 'scratch prefix too small' if words > entry.last
        return entry.first
      end
      address = (1 << 30) + @scratch_prefix.values.sum(&:last)
      @scratch_prefix[name] = [address,words]
      address
    end

    # Largest first; a temporary goes below a placed one only if their
    # lifetimes are disjoint in SPANS and in each of OTHERS (see Graph).
    def pack_temporaries(spans, base, others = [])
      locations = {}
      regions = []
      overlap = ->(x, y) { x && y && x.first <= y.last && y.first <= x.last }
      private_end = base
      base = (1 << 30) + @scratch_prefix.values.sum(&:last) if @shared_scratch
      stop = base
      spans.sort_by { |addr,(first,_)| [-@temporary.fetch(addr),first] }.each do |addr,(first,last)|
        size = @temporary.fetch(addr)
        start = base
        regions.each do |offset,limit,from,to,other|
          next if (last < from || first > to) && others.none? { |o| overlap.(o[addr], o[other]) }
          break if start+size <= offset
          start = [start,limit].max
        end
        finish = start+size
        regions.insert(regions.bsearch_index { |r| r.first >= start } || regions.size,[start,finish,first,last,addr])
        locations[addr] = start
        stop = [stop,finish].max
      end
      if @shared_scratch
        @scratch_bytes = (stop-(1 << 30))*4
        raise RangeError, 'scratch exceeds the storage buffer limit' if @scratch_bytes > 0xffff_ffff
        stop = private_end
      end
      [locations,stop]
    end

    # Pipelines sharing the same tensor layout share one specialization. The
    # primary decode pipeline is created before its layout is available.
    def workspace_masks
      return @workspace_masks if @workspace_masks
      kernels = @prompt_kernels.invert
      variants = @variants.invert
      primary = [decode_shader, attention_shader, 'prepare']
      masks = {}
      @workspace_sources = {}
      bind = lambda do |op, words|
        id = op.first
        shared = words.each_index.sum { |i| words[i] >> 30 == 1 ? 1 << i : 0 }
        if id.zero? || (masks.key?(id) && masks[id].last != shared)
          shader, formats = kernels[id]
          shader ||= primary[id] || 'tile_matvec'
          formats ||= variants[id]
          variant = prompt_kernel(shader, formats, storage: shared)
          @workspace_sources[variant] = id
          op[0] = id = variant
        end
        masks[id] = [0xffff ^ shared, shared]
      end
      @dispatches.each { |op| bind.call(op,op[2]) }
      schedules = [@prompt_dispatches,*(@tails || {}).values.map(&:last),*(@full_tails || {}).values.map(&:last),*(@verify || {}).values.map(&:last)]
      schedules.compact.each do |schedule|
        schedule.each { |op| bind.call(op,op[1].unpack('L16')) }
      end
      @workspace_masks = masks
    end

    def attention_workspace(stride, slots)
      return super unless @sparse && @batch >= 64
      alloc(stride,rows:slots)
    end

    def pinned_temporaries
      pins = super - [@input,@output]
      pins << @output if @retain_output
      pins << @input if @bridge
      pins
    end
  end

  class Qwen4CompletionGraph < Qwen4PromptGraph
    def full_mode_for(width) = @full_modes&.[](width)

    private

    def pinned_temporaries
      @shared_scratch ? super - [@ple_input] : super
    end

    def pack_temporaries(spans,base,others = [])
      spans.fetch(@ple_input)[0] = 0 if @shared_scratch && @ple_input
      super
    end

    def build_prompt_schedule
      super
      mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
      build_tail_schedules { super }
      build_full_last_layer_schedules if @dynamic_tails
    end

    # Full last-layer schedules include the last prompt token in the final
    # prefill batch and compute its trunk output lane for the head graph.
    def build_full_last_layer_schedules
      return unless @cache_only_prompt
      full = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @full_last_layer_prompt = true
      @full_modes = {}
      @full_tails = {}
      @full_modes[@batch] = Compute::Mode.full_last(@batch)
      Graph.instance_method(:build_prompt_schedule).bind_call(self)
      mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
      @full_tails[@full_modes[@batch]] = [@batch,@prompt_base,@prompt_params,@prompt_dispatches]
      @tail_modes.each do |width,_mode|
        @batch = width
        @expert_order = nil
        Graph.instance_method(:build_prompt_schedule).bind_call(self)
        mark_independent_projections(@prompt_dispatches) { |op| [op[0],op[1].unpack('L16')] }
        mode = Compute::Mode.full_last(width)
        @full_modes[width] = mode
        @full_tails[mode] = [width,@prompt_base,@prompt_params,@prompt_dispatches]
      end
      @full_last_layer_prompt = false
      @batch,@prompt_base,@prompt_params,@prompt_dispatches = full
    end
  end
end
