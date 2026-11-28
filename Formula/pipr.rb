class Pipr < Formula
  desc "Fast lossless archiver with encrypted filenames"
  homepage "https://github.com/alexafoot911-web/pipr"
  url "https://github.com/alexafoot911-web/pipr/archive/464f56e8c887cda6b61e407bb5b5038fef4aeab6.tar.gz"
  sha256 "4253b934bc45a6ac2e009810325241558a0098c64538229732e0dd62b8d99c5c"
  version "0.1.0"
  license "MIT"

  uses_from_macos "libarchive"
  uses_from_macos "zlib"

  on_macos do
    depends_on xcode: :build
  end

  def install
    if OS.linux?
      system "make", "PORTABLE=1", "pipr"
    else
      system "make", "pipr"
    end
    bin.install "pipr"
  end

  test do
    input = testpath/"hello.txt"
    input.write("hello pipr\n" * 128)
    system bin/"pipr", "c", "-q", input, testpath/"hello.pipr"
    system bin/"pipr", "t", testpath/"hello.pipr"
    system bin/"pipr", "d", "-q", testpath/"hello.pipr", testpath/"hello.out"
    assert_equal input.read, (testpath/"hello.out").read
  end
end
