require 'minitest/autorun'
require 'minitest/mock'
require_relative '../lib/citri/engine/qwen4/strixhalo/prompt_cache'

class PromptCacheTest < Minitest::Test
  # Model the distinction between position-indexed attention rows and recurrent
  # state, which can rewind only to a saved boundary.
  class Target
    attr_writer :sampling
    attr_reader :tokens
    def initialize
      @tokens, @rows = [], []
    end
    def position = @tokens.size
    def use(_slot); end
    def state_bytes = 16
    def kv_bytes(n) = 8*n
    def snapshot = position
    def rewind(n,state)
      raise 'wrong checkpoint' unless (state || 0) == n
      @tokens.slice!(n..)
      raise 'wrong attention rows' unless @rows.first(n) == @tokens
    end
    def prefill(ids)
      n = position
      @rows[n,ids.size] = ids
      @tokens.concat(ids)
      yield n,ids.size
    end
    def transfer_kv(n, data, stored_tokens=nil, from: 0)
      if stored_tokens
        @rows[from,n-from] = Marshal.load(data.first)
      else
        data << Marshal.dump(@rows[from...n])
      end
    end
  end

  def setup
    @sampling = Citri::Engine::Qwen4::StrixHalo::Sampling.new
  end

  class ModelStub
    attr_reader :metadata, :tensors
    def initialize(file_type, tensors: {})
      @metadata = {'general.file_type'=>file_type}
      @tensors = tensors
    end
  end
  class TensorStub
    attr_reader :type
    def initialize(type) = @type = type
  end

  def test_stock_qwen4_prefill_batch_heuristic
    model = ModelStub.new(7)
    assert_equal 32, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(63, model: model)
    assert_equal 512, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(64, verifier: true, model: model)
    assert_equal 256, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(64, model: model)
    assert_equal 512, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(181, verifier: true, model: model)
    assert_equal 256, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(181, model: model)
    assert_equal 512, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(4096, verifier: true, model: model)
    assert_equal 768, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(4096, model: model)
    assert_equal 128, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(4096, model: model, looped: true)
    requantized = ModelStub.new(15)
    assert_equal 32, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(181, verifier: true, model: requantized)
    assert_equal 32, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(181, model: requantized)
  end

  def test_wide_qwen4_prefill_batch_special_cases
    meta = {'general.file_type'=>23, 'general.name'=>'Bf16',
            'qwen4exp.embedding_length'=>2048, 'qwen4exp.expert_feed_forward_length'=>512,
            'qwen4exp.expert_count'=>256, 'qwen4exp.expert_used_count'=>8}
    tensors = {'blk.0.ffn_gate_exps.weight'=>TensorStub.new('IQ2_XXS'),
               'blk.0.ffn_down_exps.weight'=>TensorStub.new('IQ3_S')}
    model = Struct.new(:metadata, :tensors).new(meta, tensors)
    assert_equal 768, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(32767, model: model)
    assert_equal 4096, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(32768, model: model)
    assert_equal 4096, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(262144, verifier: true, model: model)
    assert_equal 128, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(65536, model: model, looped: true)
    meta['qwen4exp.expert_count'] = 128
    assert_equal 512, Citri::Engine::Qwen4::StrixHalo::Qwen4.prefill_batch(65536, verifier: true, model: model)
  end

  def test_supported_batches_include_strix_halo_widths
    [0,33,63,65536].each do |batch|
      error = assert_raises(ArgumentError) { Citri::Engine::Qwen4::StrixHalo::Qwen4.new(nil,[],1,batch:batch) }
      assert_match(/supported batches/, error.message)
    end
  end

  def test_vulkan_kv_chunks
    skip unless ENV['CITRI_VULKAN_MODEL'] && defined?(Citri::Engine::Qwen4::StrixHalo::Compute::Context)
    vk = Citri::Engine::Qwen4::StrixHalo::Compute
    io = Citri::SpillFile.open
    vk.open(4096,File.expand_path('../build/prepare.spv',__dir__)) do |ctx,arena|
      # A final partial chunk and a nonzero file offset exercise both cursors.
      bytes = (1..37).to_a.pack('L*')
      arena[0,bytes.size] = bytes
      vk.check(vk.upload(ctx))
      vk::TransferArena.new(ctx,[[0,16]])
      vk.transfer_kv(ctx,0,0,64,bytes.size,io.fileno,11,false)
      assert_equal bytes,io.pread(bytes.size,11)
      vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true)
      assert_equal bytes,vk.transfer_kv(ctx,512,0,64,bytes.size,nil,nil,false)
      io.truncate(11+bytes.size-1)
      assert_raises(IOError) { vk.transfer_kv(ctx,512,0,64,bytes.size,io.fileno,11,true) }
    end
  ensure
    io&.close
  end

  def test_vulkan_session_restore
    path = ENV['CITRI_VULKAN_MODEL']
    skip unless path && defined?(Citri::Engine::Qwen4::StrixHalo::Compute::Context)
    [[:file,1],[:ram,1],[:ram,2]].each do |storage,gpu_sessions|
      c = Citri::Engine::Qwen4::StrixHalo::PromptCache.new(Citri::Engine::Qwen4::StrixHalo::GGUF.new(path),nil,4096,storage:storage,gpu_sessions:gpu_sessions)
      # Exercise a full prompt batch and a tail before switching sessions.
      a = Array.new(69) { |i| 100+i }
      assert_equal 0,warm(c,a)
      target = c.instance_variable_get(:@target)
      expected = [a.last,3].map { |id| target.step(id) }
      assert_equal 0,warm(c,a.reverse)
      session = c.instance_variable_get(:@sessions).first
      # With two on the GPU, the other session stays there.
      gpu_sessions > 1 ? assert_nil(session) : assert_equal(target.kv_bytes(a.size+1),session.pieces.map(&:last).sum(&:bytes))
      # First restore a shorter prefix, then the live end of the sequence.
      assert_equal a.size-1,warm(c,a)
      assert_equal expected.first,target.step(a.last)
      assert_equal a.size-1,warm(c,a.reverse)
      assert_equal a.size,warm(c,a+[3])
      assert_equal expected.last,target.step(3)
    ensure
      c&.close
    end
  end

  # The default context shrinks to what fits; an explicit one doesn't.
  def test_context_is_planned_to_fit
    cache = Citri::Engine::Qwen4::StrixHalo::PromptCache
    size = Struct.new(:capacity) { def bytes = (1000 << 20) + capacity*11_000 }
    plan = ->(tokens,mib,explicit) { cache.plan(tokens,explicit:explicit,available:mib << 20) { |n| size.new(n) }.capacity }
    assert_equal 262_144, plan.(262_144,3850,false)
    capacity = plan.(262_144,2000,false)
    assert_equal 0, capacity % cache::STEP
    room = (2000 << 20) - cache::MARGIN
    assert_operator size.new(capacity).bytes, :<=, room
    assert_operator size.new(capacity+cache::STEP).bytes, :>, room
    assert_equal 4096, plan.(262_144,1150,false)
    assert_match(/too little/, assert_raises(RuntimeError) { plan.(262_144,1100,false) }.message)
    # No margin when explicit.
    assert_equal 90_000, plan.(90_000,1945,true)
    assert_match(/up to \d+ tokens fit/, assert_raises(RuntimeError) { plan.(90_000,1900,true) }.message)
    assert_match(/no context fits/, assert_raises(RuntimeError) { plan.(90_000,900,true) }.message)
  end

  def test_dflash2_adaptive_default_thresholds
    model = ModelStub.new(7)
    assert Citri::Engine::Qwen4::StrixHalo::Support.dflash2_adaptive_default?(model, 63)
    refute Citri::Engine::Qwen4::StrixHalo::Support.dflash2_adaptive_default?(model, 64)
    refute Citri::Engine::Qwen4::StrixHalo::Support.dflash2_adaptive_default?(model, 256)
    assert Citri::Engine::Qwen4::StrixHalo::Support.dflash2_adaptive_default?(model, 257)
  end

  def test_session_planning_accounts_for_staging_and_allocation_limit
    q = Citri::Engine::Qwen4::StrixHalo
    available = 1000 << 20
    arenas = 300 << 20
    session = 50 << 20
    staging = 200 << 20
    max_alloc = 4 << 30
    q::Compute.stub(:vram_available, available) do
      q::Compute.stub(:max_allocation_size, max_alloc) do
        cache = q::PromptCache.new(nil, nil, 4096, gpu_index: nil)
        assert_equal 8, cache.send(:plan_sessions, arenas, session, staging_peak: staging, max_slot_bytes: session)
        cache = q::PromptCache.new(nil, nil, 4096, gpu_index: nil)
        assert_equal 6, cache.send(:plan_sessions, arenas, session, staging_peak: 300 << 20, max_slot_bytes: session)
        cache = q::PromptCache.new(nil, nil, 4096, gpu_index: nil, gpu_sessions: 11)
        assert_match(/10 of the 11/, assert_raises(ArgumentError) {
          cache.send(:plan_sessions, arenas, session, staging_peak: staging, max_slot_bytes: session)
        }.message)
        cache = q::PromptCache.new(nil, nil, 4096, gpu_index: nil)
        assert_equal 18, cache.send(:plan_sessions, 0, session, staging_peak: 0, max_slot_bytes: session)
      end
    end
    q::Compute.stub(:vram_available, 10_000 << 20) do
      q::Compute.stub(:max_allocation_size, max_alloc) do
        cache = q::PromptCache.new(nil, nil, 4096, gpu_index: nil)
        assert_equal 81, cache.send(:plan_sessions, 0, session, staging_peak: 0, max_slot_bytes: session)
      end
    end
  end

  def test_cached_tails_cover_any_remainder
    graph = Citri::Engine::Qwen4::StrixHalo::Qwen4PromptGraph
    mode = Citri::Engine::Qwen4::StrixHalo::Compute::Mode
    [32,64,128,256,512,768,4096,8192].each do |batch|
      modes = graph.tail_modes(batch, nil, cached: true)
      widths, slots = modes.transpose
      assert_equal widths.uniq.sort.reverse, widths
      assert_equal widths.map { |w| mode.prefill(w) }, slots
      # Largest first, each at most once, leaves at most one token for the
      # one-row schedule.
      (0...batch).each do |n|
        assert_operator widths.reduce(n) { |left,w| left >= w ? left-w : left }, :<=, 1
      end
    end
  end

  def test_dynamic_tail_modes_for_cli_remainders
    graph = Citri::Engine::Qwen4::StrixHalo::Qwen4PromptGraph
    mode = Citri::Engine::Qwen4::StrixHalo::Compute::Mode
    modes = graph.tail_modes(768, 181, dynamic: true)
    assert_equal [[128, mode.prefill(128)], [64, mode.prefill(64)], [32, mode.prefill(32)], [21, mode.prefill(21)]], modes
    modes = graph.tail_modes(4096, 31, dynamic: true)
    widths = modes.map(&:first)
    assert_includes widths, 3968
    assert_includes widths, 1024
    assert_includes widths, 256
    assert_equal widths.uniq.sort.reverse, widths
  end

  # Checkpoints thin out with distance from the tail. The kept set stays valid
  # as the tail advances, so a dropped position is never needed again, and a
  # rewind of d tokens re-prefills at most max(SPACING, GROWTH*d) tokens.
  def test_checkpoints_thin_out_geometrically_from_the_tail
    spacing = Citri::Engine::Qwen4::StrixHalo::PromptCache::SPACING
    growth = Citri::Engine::Qwen4::StrixHalo::PromptCache::GROWTH
    thin = Citri::Engine::Qwen4::StrixHalo::PromptCache.method(:thin_checkpoints)
    {32 => 12, 128 => 16}.each do |blocks,limit|
      set = []
      tails = (1..blocks).flat_map { |i| [i*spacing-1234, i*spacing] }
      tails.each do |tail|
        kept = thin.(set,tail)
        assert_empty kept - set
        set = kept << tail
        # Every later tail accepts the current set without changes.
        assert_equal set - [tail], thin.(set - [tail],tail) if tail == tails.last
      end
      tail = tails.last
      assert_operator set.size, :<=, limit
      (spacing...tail).step(997) do |r|
        nearest = ([0] + set.select { |n| n <= r }).max
        assert_operator r-nearest, :<=, [spacing, growth*(tail-r)].max
      end
    end
  end

  def with_cache(ram_mib: 8192)
    cache = Citri::Engine::Qwen4::StrixHalo::PromptCache.new(nil,nil,32768,ram_mib:ram_mib)
    open = ->(*, **, &ready) { ready.call(Target.new) }
    q = Citri::Engine::Qwen4::StrixHalo
    q::PromptCache.stub(:build, q::PromptCache::Build.new(32768)) { q::Qwen4Verifier.stub(:open, open) { yield cache } }
  ensure
    cache.close
  end

  def warm(cache, ids, reuse:true)
    cache.generate(ids,0,sampling:@sampling,seed:1,reuse:reuse)
    cache.cached_tokens
  end

  def test_sessions_restore_exact_rows
    with_cache do |cache|
      %w[A B C D E].each { |k| assert_equal 0,warm(cache,[k,2,3]) }
      %w[A C B E D].each { |k| assert_equal 2,warm(cache,[k,2,3]) }
    end
  end

  def test_branch_uses_valid_checkpoint_and_discards_abandoned_suffix
    with_cache do |cache|
      ids = (0...17000).to_a
      assert_equal 0,warm(cache,ids)
      edit = ids.dup
      edit[12000] = -1
      assert_equal 8192,warm(cache,edit)
      assert_equal edit.size-1,warm(cache,edit)
      assert_equal 0,warm(cache,edit,reuse:false)
    end
  end

  def test_zero_host_budget_retains_only_live_state
    with_cache(ram_mib:0) do |cache|
      assert_equal 0,warm(cache,[1,2,3])
      assert_equal 2,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,2,3])
      assert_equal 0,warm(cache,[1,2,3])
    end
  end

  def test_automatic_restore_and_model_graph_change
    with_cache do |cache|
      assert_equal 0,warm(cache,[1,2,3,4])
      assert_equal 0,warm(cache,[5,6,7,8])
      assert_equal 3,warm(cache,[1,2,3,9])
      @sampling = Citri::Engine::Qwen4::StrixHalo::Sampling.new(temperature:0.5,top_k:4)
      assert_equal 3,warm(cache,[1,2,3,4])
    end
  end
end
