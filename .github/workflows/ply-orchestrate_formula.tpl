class PlyOrchestrate < Formula
  desc "Ply server: registry, capacity planner and assignment messenger for a pool of Ply Agents. Never holds the model itself"
  homepage "https://github.com/Akinus21/ply-orchestrate"
  version "{{VERSION}}"

  on_intel do
    url "{{URL}}"
    sha256 "{{SHA256}}"
  end

  on_arm do
    url "{{URL_ARM}}"
    sha256 "{{SHA256_ARM}}"
  end

  def install
    bin.install "ply-orchestrate"
  end

  service do
    run [opt_bin/"ply-orchestrate"]
    keep_alive true
    log_path var/"log/ply-orchestrate.log"
    error_log_path var/"log/ply-orchestrate.log"
  end

  test do
    assert_predicate bin/"ply-orchestrate", :executable?
    assert_match "ply-orchestrate", shell_output("#{bin}/ply-orchestrate --version")
  end
end
