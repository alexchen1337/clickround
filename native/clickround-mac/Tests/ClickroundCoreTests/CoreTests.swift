import Foundation
import XCTest
@testable import ClickroundCore

#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

final class CoreTests: XCTestCase {
    func testRingAndSlotHeaderStridesAndSizes() {
        XCTAssertEqual(MemoryLayout<RingHeader>.stride, 64)
        XCTAssertEqual(MemoryLayout<RingHeader>.size, 64)
        XCTAssertEqual(MemoryLayout<SlotHeader>.stride, 64)
        XCTAssertEqual(MemoryLayout<SlotHeader>.size, 64)
        XCTAssertEqual(RING_HEADER_BYTES, 256)
        XCTAssertEqual(SLOT_HEADER_BYTES, 64)
    }

    func testSharedFrameRingWraparoundSeqlockAndFlags() throws {
        let tempDir = FileManager.default.temporaryDirectory
        let ringURL = tempDir.appendingPathComponent("clickround_ring_\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: ringURL) }

        let width = 64
        let height = 32
        let bytesPerFrame = width * height * 3

        let writer = try SharedFrameRing(
            fileURL: ringURL,
            maxPixelBytes: bytesPerFrame,
            slotCount: RING_SLOT_COUNT,
            create: true
        )
        defer { writer.close() }

        let reader = try SharedFrameRing(
            fileURL: ringURL,
            maxPixelBytes: bytesPerFrame,
            slotCount: RING_SLOT_COUNT,
            create: false
        )
        defer { reader.close() }

        XCTAssertNil(reader.readLatestSlot())
        XCTAssertEqual(reader.flags(), 0)

        writer.setFlag(FLAG_HUMAN_OVERRIDE, enabled: true)
        XCTAssertEqual(reader.flags() & FLAG_HUMAN_OVERRIDE, FLAG_HUMAN_OVERRIDE)

        writer.setFlag(FLAG_STREAM_RUNNING, enabled: true)
        XCTAssertEqual(reader.flags(), FLAG_HUMAN_OVERRIDE | FLAG_STREAM_RUNNING)

        writer.setFlag(FLAG_HUMAN_OVERRIDE, enabled: false)
        XCTAssertEqual(reader.flags(), FLAG_STREAM_RUNNING)

        for frameIdx in 1...10 {
            let fillByte = UInt8((frameIdx * 17) & 0xFF)
            let expectedHash = UInt64(0xCAFE_0000_0000_0000) | UInt64(frameIdx)
            let (seq, slot) = try writer.writeSlot(
                width: UInt32(width),
                height: UInt32(height),
                logicalWidth: 1280,
                logicalHeight: 800,
                displayOriginX: -100,
                displayOriginY: 25,
                timestampNs: UInt64(frameIdx * 1_000_000),
                frameHash: expectedHash,
                dirtyTileCount: UInt32(frameIdx),
                totalTileCount: 2,
                pixelFormat: PIXEL_FORMAT_RGB888
            ) { dstPtr, capacity in
                XCTAssertGreaterThanOrEqual(capacity, bytesPerFrame)
                memset(dstPtr, Int32(fillByte), bytesPerFrame)
            }

            XCTAssertEqual(seq, UInt64(frameIdx))
            XCTAssertEqual(slot, (frameIdx - 1) % Int(RING_SLOT_COUNT))

            guard let (header, data) = reader.readLatestSlot() else {
                XCTFail("Expected slot to be readable at frame \(frameIdx)")
                return
            }
            XCTAssertEqual(header.seq, UInt64(frameIdx))
            XCTAssertEqual(header.width, UInt32(width))
            XCTAssertEqual(header.height, UInt32(height))
            XCTAssertEqual(header.logicalWidth, 1280)
            XCTAssertEqual(header.logicalHeight, 800)
            XCTAssertEqual(header.displayOriginX, -100)
            XCTAssertEqual(header.displayOriginY, 25)
            XCTAssertEqual(header.frameHash, expectedHash)
            XCTAssertEqual(header.dirtyTileCount, UInt32(frameIdx))
            XCTAssertEqual(header.totalTileCount, 2)
            XCTAssertEqual(header.pixelFormat, PIXEL_FORMAT_RGB888)
            XCTAssertEqual(data.count, bytesPerFrame)
            XCTAssertEqual(data.first, fillByte)
            XCTAssertEqual(data.last, fillByte)
        }

        let ringHeader = reader.ringHeader()
        XCTAssertEqual(ringHeader?.magic, RING_MAGIC)
        XCTAssertEqual(ringHeader?.version, RING_VERSION)
        XCTAssertEqual(ringHeader?.slotCount, RING_SLOT_COUNT)
        XCTAssertEqual(ringHeader?.writeSeq, 10)
        XCTAssertEqual(ringHeader?.latestSlot, 0)
    }

    func testSharedFrameRingShmNameLimit() {
        let tooLong = "/" + String(repeating: "a", count: 40)
        XCTAssertThrowsError(
            try SharedFrameRing(shmName: tooLong, maxPixelBytes: 1024, create: true)
        ) { error in
            guard case SharedFrameRingError.nameTooLong = error else {
                XCTFail("Expected nameTooLong error, got \(error)")
                return
            }
        }
    }

    func testTileDifferIdenticalAndSingleTileMutation() {
        let differ = TileDiffer()
        let width = 96
        let height = 64
        let bpp = 3
        var frame = Data(repeating: 0x2A, count: width * height * bpp)

        let first = differ.diff(data: frame, width: width, height: height, pixelFormat: PIXEL_FORMAT_RGB888)
        XCTAssertEqual(first.totalTileCount, 6)
        XCTAssertEqual(first.dirtyTileCount, 6)

        let second = differ.diff(data: frame, width: width, height: height, pixelFormat: PIXEL_FORMAT_RGB888)
        XCTAssertEqual(second.totalTileCount, 6)
        XCTAssertEqual(second.dirtyTileCount, 0)
        XCTAssertEqual(second.frameHash, first.frameHash)

        // Mutate a single pixel in tile (tx=1, ty=1) -> pixel (40, 40)
        let mutatedOffset = (40 * width + 40) * bpp
        frame[mutatedOffset] = 0x99

        let third = differ.diff(data: frame, width: width, height: height, pixelFormat: PIXEL_FORMAT_RGB888)
        XCTAssertEqual(third.totalTileCount, 6)
        XCTAssertEqual(third.dirtyTileCount, 1)
        XCTAssertNotEqual(third.frameHash, first.frameHash)

        let fourth = differ.diff(data: frame, width: width, height: height, pixelFormat: PIXEL_FORMAT_RGB888)
        XCTAssertEqual(fourth.dirtyTileCount, 0)
        XCTAssertEqual(fourth.frameHash, third.frameHash)
    }

    func testTileDifferBGRAAndNonAlignedDimensions() {
        let differ = TileDiffer()
        let width = 100
        let height = 70
        let bpp = 4
        var frame = Data(repeating: 0x10, count: width * height * bpp)

        let first = differ.diff(data: frame, width: width, height: height, pixelFormat: PIXEL_FORMAT_BGRA8888)
        XCTAssertEqual(first.totalTileCount, 12) // ceil(100/32)=4, ceil(70/32)=3 -> 12
        XCTAssertEqual(first.dirtyTileCount, 12)

        frame[(69 * width + 99) * bpp + 2] = 0xFF
        let second = differ.diff(data: frame, width: width, height: height, pixelFormat: PIXEL_FORMAT_BGRA8888)
        XCTAssertEqual(second.dirtyTileCount, 1)
    }

    func testWireProtocolPartialChunkedReassemblyJSONAndAudio() throws {
        let cmd = DaemonCommand(
            id: "cmd-42",
            op: "click",
            params: [
                "x": .double(0.5),
                "y": .double(0.25),
                "normalized": .bool(true),
                "clicks": .int(2),
            ]
        )
        let cmdWire = try WireCodec.encodeJSONCommand(cmd)

        let samples: [Float] = (0..<320).map { i in
            sinf(Float(i) * 0.1) * 0.5
        }
        let pcm = AudioPCMFrame(
            timestampNs: 9_876_543_210,
            sampleRate: 16_000,
            samples: samples
        )
        let pcmWire = WireCodec.encodeAudioFrame(pcm)

        let resp = DaemonResponse(
            id: "cmd-42",
            ok: true,
            result: [
                "frame_hash": JSONValue.from(0xCBF2_9CE4_8422_2325),
                "clicked": .bool(true),
            ],
            error: nil,
            latencyUs: 185
        )
        let respWire = try WireCodec.encodeJSONResponse(resp)

        // Verify snake_case latency_us on the JSON payload
        let respPayload = respWire.subdata(in: 5..<respWire.count)
        let respJSON = try XCTUnwrap(String(data: respPayload, encoding: .utf8))
        XCTAssertTrue(respJSON.contains("\"latency_us\":185"))
        let decodedResp = try JSONDecoder().decode(DaemonResponse.self, from: respPayload)
        XCTAssertEqual(decodedResp, resp)
        XCTAssertEqual(decodedResp.result?["frame_hash"]?.uintVal, 0xCBF2_9CE4_8422_2325)

        var combined = Data()
        combined.append(cmdWire)
        combined.append(pcmWire)
        combined.append(respWire)

        // Split across arbitrary irregular chunk boundaries (1, 2, 3, 7, 13 bytes)
        let chunkSizes = [1, 2, 3, 7, 13, 5, 19]
        var decoder = WireFrameDecoder()
        var decodedFrames: [(WireMessageType, Data)] = []

        var offset = 0
        var chunkIdx = 0
        while offset < combined.count {
            let step = min(chunkSizes[chunkIdx % chunkSizes.count], combined.count - offset)
            let piece = combined.subdata(in: offset..<(offset + step))
            decodedFrames.append(contentsOf: decoder.append(piece))
            offset += step
            chunkIdx += 1
        }

        XCTAssertEqual(decodedFrames.count, 3)
        XCTAssertEqual(decodedFrames[0].0, .jsonCommand)
        XCTAssertEqual(decodedFrames[1].0, .audioPcmFrame)
        XCTAssertEqual(decodedFrames[2].0, .jsonResponse)

        let roundtripCmd = try JSONDecoder().decode(DaemonCommand.self, from: decodedFrames[0].1)
        XCTAssertEqual(roundtripCmd, cmd)

        let roundtripPCM = try AudioPCMFrame.decodePayload(decodedFrames[1].1)
        XCTAssertEqual(roundtripPCM.timestampNs, pcm.timestampNs)
        XCTAssertEqual(roundtripPCM.sampleRate, 16_000)
        XCTAssertEqual(roundtripPCM.samples.count, 320)
        for (a, b) in zip(roundtripPCM.samples, pcm.samples) {
            XCTAssertEqual(a.bitPattern, b.bitPattern)
        }

        let roundtripResp = try JSONDecoder().decode(DaemonResponse.self, from: decodedFrames[2].1)
        XCTAssertEqual(roundtripResp, resp)
    }

    func testTrajectoryStartEndAcrossSpeeds() {
        let start = Point2D(x: 120.0, y: 240.0)
        let end = Point2D(x: 840.0, y: 560.0)

        let instantPts = generateTrajectory(from: start, to: end, speed: .instant)
        XCTAssertEqual(instantPts.count, 1)
        XCTAssertEqual(instantPts.last?.point, end)
        XCTAssertEqual(instantPts.last?.delayUs, 0)

        let fastPts = generateTrajectory(from: start, to: end, speed: .fast)
        XCTAssertGreaterThan(fastPts.count, 2)
        XCTAssertEqual(fastPts.first?.point, start)
        XCTAssertEqual(fastPts.last?.point, end)

        let naturalPts = generateTrajectory(from: start, to: end, speed: .natural)
        XCTAssertGreaterThan(naturalPts.count, fastPts.count)
        XCTAssertEqual(naturalPts.first?.point, start)
        XCTAssertEqual(naturalPts.last?.point, end)

        let fastTotalUs = fastPts.reduce(0) { $0 + Int($1.delayUs) }
        let naturalTotalUs = naturalPts.reduce(0) { $0 + Int($1.delayUs) }
        XCTAssertGreaterThan(naturalTotalUs, fastTotalUs)
    }

    func testSafetyPolicyLabelsAndHotkeys() {
        let destructiveLabels = [
            "Delete",
            "Remove Account",
            "Erase All Content",
            "Format Drive",
            "Send Message",
            "Submit Form",
            "Publish Post",
            "Purchase Now",
            "Pay $49.00",
            "Checkout",
            "Transfer Funds",
            "Shutdown",
            "Restart",
            "Quit App",
            "Empty Trash",
            "Reset Settings",
        ]
        for label in destructiveLabels {
            let result = SafetyPolicy.assessLabel(label)
            XCTAssertTrue(result.isDestructive, "Expected '\(label)' to be destructive")
            XCTAssertNotNil(result.reason)
        }

        let safeLabels = ["Display", "Information", "Save Draft", "Open Tab", "Search"]
        for label in safeLabels {
            let result = SafetyPolicy.assessLabel(label)
            XCTAssertFalse(result.isDestructive, "Expected '\(label)' to be safe")
            XCTAssertNil(result.reason)
        }

        XCTAssertTrue(SafetyPolicy.assessKeyCombo(combo: "cmd+q").isDestructive)
        XCTAssertTrue(SafetyPolicy.assessKeyCombo(combo: "cmd+shift+delete").isDestructive)
        XCTAssertTrue(SafetyPolicy.assessKeyCombo(combo: "cmd+option+esc").isDestructive)
        XCTAssertTrue(SafetyPolicy.assessKeyCombo(combo: "cmd+backspace", appName: "Finder").isDestructive)
        XCTAssertTrue(SafetyPolicy.assessKeyCombo(combo: "cmd+backspace", appName: "Mail").isDestructive)
        XCTAssertFalse(SafetyPolicy.assessKeyCombo(combo: "cmd+backspace", appName: "Notes").isDestructive)
        XCTAssertFalse(SafetyPolicy.assessKeyCombo(combo: "cmd+c", appName: "Finder").isDestructive)
    }
}
