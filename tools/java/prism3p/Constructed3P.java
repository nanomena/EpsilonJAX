// SPDX-License-Identifier: GPL-3.0-only
// Adapted from Scenes.java / PlayedScene.java, Epsilon c3b4683. No random play.
package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import com.epsilon.agent.observe.*;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.engine.*;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.tile.*;
import java.util.*;

/** Hand-written recorded walls and explicit choices. Unused wall slots fill in ID order. */
final class Constructed3P {
  record Decision(Observation observation, int[] legal, String origin, int[] indicatorReds) {}
  private static final String A = "19m258p147s369s67z";
  private static final String C = "19m369p258s369s57z";

  static List<Decision> corpus() {
    List<Decision> out = new ArrayList<>();
    Scene north = new Scene("1111p23p456s78s4z5z", A, C, "4z", "9s1z");
    out.add(north.capture(0, "empty/drawn-north/ankan/riichi/twins"));
    north.play("0:NUKI");
    out.add(north.capture(0, "one-event/held-north"));
    north.play("0:NUKI");
    out.add(north.capture(0, "two-nuki/replacement"));

    Scene kyushu = new Scene("19m19p19s1234567z", A, C, "2p", "");
    out.add(kyushu.capture(0, "empty/kyushu"));
    Scene tsumo = new Scene("123p456p789p11s33z", A, C, "1s", "");
    out.add(tsumo.capture(0, "empty/tsumo"));
    Scene twins = new Scene("123p405p789s11z4z5z", A, C, "5p", "");
    out.add(twins.capture(0, "empty/red-and-normal-discard-twins"));

    Scene pon = new Scene(A, "11m369p258s147p5z6z", C, "4z", "");
    pon.play("0:DAHAI(1m)");
    out.add(pon.capture(1, "response/pon/multiple-discards"));
    pon.play("1:PON(1m)");
    out.add(pon.capture(1, "post-call-discard"));

    Scene nukiRon = new Scene("19m258p369s147s5z6z", "123p456p789s11z44z",
        "19m369p258s147s3z7z", "9p2z8p4z", "5s");
    nukiRon.play("0:DAHAI_TSUMOGIRI(9p)");
    nukiRon.play("1:RIICHI_TSUMOGIRI(S)");
    nukiRon.play("2:DAHAI_TSUMOGIRI(8p)");
    out.add(nukiRon.capture(0, "drawn-north/riichi-opponent"));
    nukiRon.play("0:NUKI");
    out.add(nukiRon.capture(1, "nuki-response/ron/pass"));

    Scene kakan = new Scene("22p19m58s9p123456z", C, "34p111s789s456p99s",
        "7z2p8p1z2p", "");
    kakan.play("0:DAHAI(E)");
    kakan.play("1:DAHAI_TSUMOGIRI(2p)");
    kakan.play("0:PON(2p)");
    kakan.play("0:DAHAI(S)");
    kakan.play("1:DAHAI_TSUMOGIRI(8p)");
    kakan.play("2:DAHAI_TSUMOGIRI(E)");
    out.add(kakan.capture(0, "turn/kakan"));
    kakan.play("0:KAKAN(2p)");
    out.add(kakan.capture(2, "chankan/ron/pass"));
    return out;
  }

  static final class Scene {
    final Engine engine = new Engine(TENHOU_3P);
    final RuleWorkspace ws = new RuleWorkspace(TENHOU_3P);
    final RoundStart start;
    Boundary boundary;
    Scene(String h0, String h1, String h2, String draws, String rinshan) {
      this(h0, h1, h2, draws, rinshan, RoundStart.first(TENHOU_3P));
    }
    Scene(String h0, String h1, String h2, String draws, String rinshan, RoundStart start) {
      this(h0,h1,h2,draws,rinshan,start,Face.M9);
    }
    Scene(String h0, String h1, String h2, String draws, String rinshan, RoundStart start, Face indicator) {
      this.start=start;
      WallBuilder wall = new WallBuilder();
      String[] hands = {h0, h1, h2};
      for (int seat = 0; seat < 3; seat++) {
        Face[] faces = faces(hands[seat]);
        if (faces.length != 13) throw new IllegalArgumentException("hand size: " + hands[seat]);
        for (int i = 0; i < 13; i++) wall.place(Wall.dealtPosition(TENHOU_3P, Math.floorMod(seat-start.round(), 3), i), faces[i]);
      }
      Face[] live = faces(draws), replacement = faces(rinshan);
      for (int i = 0; i < live.length; i++) wall.place(Wall.livePosition(TENHOU_3P, i), live[i]);
      for (int i = 0; i < replacement.length; i++) wall.place(Wall.rinshanPosition(TENHOU_3P, i + 1), replacement[i]);
      wall.place(Wall.indicatorPosition(TENHOU_3P, 0), indicator);
      engine.startRecordedRound(start, wall.finish());
      boundary = engine.advance(ws);
    }
    Decision capture(int seat, String origin) {
      if (boundary != Boundary.DECISIONS) throw new IllegalStateException(origin + ": " + boundary);
      Decisions decisions = engine.decisions();
      int slot = decisions.slotOf(seat);
      if (slot < 0) throw new IllegalStateException(origin + ": no decision for " + seat);
      ObservationBatch batch = new ObservationBatch(TENHOU_3P, 4096);
      int index = new ObservationWriter(TENHOU_3P).capture(engine.view(seat), decisions, slot, batch);
      long[] words = Arrays.copyOfRange(batch.words(), batch.start(index), batch.start(index) + batch.longs(index));
      int[] legal = new int[decisions.legalCount(slot)];
      for (int a = 0; a < legal.length; a++) legal[a] = decisions.legal(slot, a);
      SeatView view=engine.view(seat);
      int[] indicatorReds=new int[view.indicatorCount()];
      for(int i=0;i<indicatorReds.length;i++)indicatorReds[i]=TENHOU_3P.tiles().red(view.indicator(i))?1:0;
      return new Decision(new Observation(TENHOU_3P).bind(words, 0), legal, origin, indicatorReds);
    }
    void play(String... picks) {
      if (boundary != Boundary.DECISIONS) throw new IllegalStateException("no pending decision");
      Decisions decisions = engine.decisions();
      int[] choices = new int[decisions.size()];
      for (int slot = 0; slot < choices.length; slot++) {
        String name = "PASS";
        for (String pick : picks) if (pick.startsWith(decisions.seat(slot) + ":")) name = pick.substring(2);
        choices[slot] = -1;
        for (int a = 0; a < decisions.legalCount(slot); a++) {
          if (Action.of(decisions.legal(slot, a)).toString().equals(name)) choices[slot] = a;
        }
        if (choices[slot] < 0) throw new IllegalStateException("illegal recipe: " + name + " for " + decisions.seat(slot));
      }
      boundary = engine.commit(choices, ws);
    }
    void choose(int seat, int code) {
      Decisions d=engine.decisions();int[] picks=new int[d.size()];
      for(int slot=0;slot<d.size();slot++) {
        int wanted=d.seat(slot)==seat ? code:Action.code(Action.Type.PASS);
        picks[slot]=-1;
        for(int a=0;a<d.legalCount(slot);a++)if(d.legal(slot,a)==wanted)picks[slot]=a;
        if(picks[slot]<0)throw new IllegalStateException("illegal constructed choice "+Action.of(wanted)+" seat "+d.seat(slot));
      }
      boundary=engine.commit(picks,ws);
    }
    void passResponses() {
      while(boundary==Boundary.DECISIONS && engine.decisions().kind(0)!=EngineDecisionKind.TURN &&
          engine.decisions().kind(0)!=EngineDecisionKind.POST_CALL_DAHAI)play();
    }
  }

  private static final class WallBuilder {
    final int[] wall = new int[TENHOU_3P.tiles().size()];
    final boolean[] used = new boolean[Tiles.PHYSICAL_IDS];
    WallBuilder() { Arrays.fill(wall, Wall.UNKNOWN); }
    void place(int position, Face face) {
      if (wall[position] != Wall.UNKNOWN) throw new IllegalArgumentException("duplicate wall position");
      for (int copy = 0; copy < 4; copy++) {
        int id = Tiles.physicalId(face.kind(), copy);
        if (!used[id] && TENHOU_3P.tiles().contains(id) && TENHOU_3P.tiles().red(id) == face.red()) {
          used[id] = true; wall[position] = id; return;
        }
      }
      throw new IllegalArgumentException("no free physical tile: " + face);
    }
    int[] finish() {
      int next = 0;
      for (int i = 0; i < wall.length; i++) if (wall[i] == Wall.UNKNOWN) {
        while (used[next] || !TENHOU_3P.tiles().contains(next)) next++;
        wall[i] = next; used[next] = true;
      }
      return wall;
    }
  }
  private static Face[] faces(String text) {
    List<Face> out = new ArrayList<>();
    int begin = 0;
    for (int at = 0; at < text.length(); at++) if (!Character.isDigit(text.charAt(at))) {
      int first = switch (text.charAt(at)) {
        case 'm' -> Tiles.M1; case 'p' -> Tiles.P1; case 's' -> Tiles.S1; case 'z' -> Tiles.TON;
        default -> throw new IllegalArgumentException(text);
      };
      for (int i = begin; i < at; i++) {
        int n = text.charAt(i) - '0';
        out.add(Face.of(first + (n == 0 ? 4 : n - 1), n == 0));
      }
      begin = at + 1;
    }
    if (begin != text.length()) throw new IllegalArgumentException(text);
    return out.toArray(Face[]::new);
  }
}
