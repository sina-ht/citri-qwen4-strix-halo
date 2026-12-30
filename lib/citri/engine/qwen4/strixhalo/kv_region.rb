require_relative 'base'
require_relative 'compute'

class Citri::Engine::Qwen4::StrixHalo
  # The verifier groups' K/V caches in device memory of their own, bound
  # sparsely in each arena (Graph#kv_ranges), so that it can be freed while
  # the image encoder needs the room and given back afterwards. Freeing
  # loses the contents: the prompt cache saves the session's K/V first, as
  # parking does, and restores it.
  #
  # It can also hold several sessions, each in a slot with its K/V and its
  # recurrent state. One slot is in use, which means that the arenas are bound
  # to its memory: what the command buffers address stays the same. The target
  # and the drafter keep the rest of a session, in host memory; they are the
  # members.
  class KVRegion
    # The bytes of a slot.
    def self.bytes(graphs) = graphs.sum { |g| g.session_ranges.sum(&:last)*4 }

    attr_reader :slots, :current

    def initialize(graphs, slots = 1)
      @graphs, @slots, @current = graphs, slots, 0
      @members = []
    end

    # The bytes of all slots.
    def bytes = @total_bytes

    def join(member) = @members << member

    def use(slot)
      return if slot == @current
      raise RangeError, "there is no session slot #{slot}" unless slot.between?(0, @slots-1)
      @members.each { |member| member.leave_slot(@current) }
      @regions.each_with_index do |region, i|
        Compute.check(Compute.select_region(region, slot*@slot_bytes[i]))
      end
      @current = slot
      @members.each { |member| member.enter_slot(slot) }
    end

    def released? = @released

    # Before graph's upload: binds its K/V ranges to the region.
    def place(graph, ctx, lifetime)
      raise ArgumentError, 'a K/V region needs a lifetime' unless lifetime
      layout(ctx, lifetime) unless @regions
      region = @graph_regions[graph]
      ranges = @placements[graph]
      return unless region && ranges
      Compute.check(Compute.place_in_region(ctx, region, 0, ranges.flatten.pack('Q*')))
    end

    def release
      @regions.each { |region| Compute.check(Compute.release_region(region)) }
      @released = true
    end

    def acquire
      @regions.each { |region| Compute.check(Compute.acquire_region(region)) }
      @released = false
    end

    private

    def layout(ctx, lifetime)
      page = Compute.region_alignment(ctx)
      raise 'the GPU cannot bind memory sparsely' if page.zero?
      @placements = {}
      @graph_regions = {}
      @regions = []
      @slot_bytes = []
      @total_bytes = 0
      @graphs.each do |g|
        ranges = (@slots > 1 ? g.session_ranges : g.kv_ranges).map { |first, words| [first*4, words*4] }
        next if ranges.empty?
        raise 'K/V ranges are not page-aligned' unless ranges.flatten.all? { |n| (n % page).zero? }
        slot_bytes = ranges.sum(&:last)
        region_bytes = slot_bytes * @slots
        region = Compute.create_region(ctx, region_bytes)
        lifetime.defer { Compute.free_region(region) }
        @regions << region
        @slot_bytes << slot_bytes
        @graph_regions[g] = region
        @placements[g] = ranges
        @total_bytes += region_bytes
      end
    end
  end

  # amdgpu's count of the VRAM in use on the GPU at a PCI address, which
  # drops some time after memory is freed: before memory goes to another
  # user, wait until the count shows the freeing.
  class VRAMCounter
    # What the count may stay above the expected value by (the driver's
    # and other processes' allocations meanwhile).
    SLACK = 64 * 2**20
    TIMEOUT = 2.0
    attr_reader :address

    def initialize(address)
      @address = address
      path = "/sys/bus/pci/devices/#{address}/mem_info_vram_used"
      @path = path if address && File.readable?(path)
    end

    def used = @path ? File.read(@path).to_i : 0

    # Waits until the block accepts the count, or TIMEOUT.
    def wait
      return unless @path
      deadline = Process.clock_gettime(Process::CLOCK_MONOTONIC) + TIMEOUT
      until yield(used)
        if Process.clock_gettime(Process::CLOCK_MONOTONIC) > deadline
          warn 'warning: freed GPU memory has not come back yet'
          return
        end
        sleep 0.005
      end
    end
  end
end
