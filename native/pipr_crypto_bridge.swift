import Foundation
import CryptoKit

private func borrowedData(_ pointer: UnsafePointer<UInt8>, _ count: Int) -> Data {
    if count == 0 { return Data() }
    return Data(bytesNoCopy: UnsafeMutableRawPointer(mutating: pointer), count: count, deallocator: .none)
}

@_cdecl("pipr_aesgcm_encrypt")
public func pipr_aesgcm_encrypt(
    _ keyPointer: UnsafePointer<UInt8>,
    _ noncePointer: UnsafePointer<UInt8>,
    _ aadPointer: UnsafePointer<UInt8>, _ aadLength: Int,
    _ inputPointer: UnsafePointer<UInt8>, _ inputLength: Int,
    _ outputPointer: UnsafeMutablePointer<UInt8>, _ outputCapacity: Int
) -> Int32 {
    guard inputLength >= 0, outputCapacity >= inputLength + 16 else { return 0 }
    do {
        let key = SymmetricKey(data: borrowedData(keyPointer, 32))
        let nonce = try AES.GCM.Nonce(data: borrowedData(noncePointer, 12))
        let input = borrowedData(inputPointer, inputLength)
        let aad = borrowedData(aadPointer, aadLength)
        let sealed = try AES.GCM.seal(input, using: key, nonce: nonce, authenticating: aad)
        guard sealed.ciphertext.count == inputLength, sealed.tag.count == 16 else { return 0 }
        sealed.ciphertext.copyBytes(to: outputPointer, count: inputLength)
        sealed.tag.copyBytes(to: outputPointer.advanced(by: inputLength), count: 16)
        return 1
    } catch {
        return 0
    }
}

@_cdecl("pipr_aesgcm_decrypt")
public func pipr_aesgcm_decrypt(
    _ keyPointer: UnsafePointer<UInt8>,
    _ noncePointer: UnsafePointer<UInt8>,
    _ aadPointer: UnsafePointer<UInt8>, _ aadLength: Int,
    _ inputPointer: UnsafePointer<UInt8>, _ inputLength: Int,
    _ outputPointer: UnsafeMutablePointer<UInt8>, _ outputCapacity: Int
) -> Int32 {
    guard inputLength >= 16, outputCapacity >= inputLength - 16 else { return 0 }
    do {
        let key = SymmetricKey(data: borrowedData(keyPointer, 32))
        let nonceData = borrowedData(noncePointer, 12)
        _ = try AES.GCM.Nonce(data: nonceData)
        var combined = Data(capacity: inputLength + 12)
        combined.append(nonceData)
        combined.append(borrowedData(inputPointer, inputLength))
        let sealed = try AES.GCM.SealedBox(combined: combined)
        let plain = try AES.GCM.open(sealed, using: key, authenticating: borrowedData(aadPointer, aadLength))
        guard plain.count == inputLength - 16 else { return 0 }
        plain.copyBytes(to: outputPointer, count: plain.count)
        return 1
    } catch {
        return 0
    }
}
