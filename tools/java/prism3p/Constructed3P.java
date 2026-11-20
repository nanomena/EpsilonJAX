// SPDX-License-Identifier: GPL-3.0-only
// Adapted from Scenes.java / PlayedScene.java, Epsilon c3b4683. No random play.
package com.epsilon.prism.model;

import static com.epsilon.mahjong.rules.Variant.TENHOU_3P;
import com.epsilon.agent.observe.*;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.engine.*;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.tile.*;
import java.util.*;

/** Hand-written recorded walls and explicit choices. Unused wall slots fill in ID order. */
final class Constructed3P {
  record Decision(Observation observation, int[] legal, String origin, int[] indicatorReds, String scene, int step) {}
  private static final String A = "19m258p147s369s67z";
  private static final String C = "19m369p258s369s57z";

  static List<Decision> corpus() {
    Corpus3P corpus=new Corpus3P();addCases(corpus);corpus.requireComplete();return corpus.decisions();
  }
  static void addCases(Corpus3P corpus) {
    corpus.run("north", run -> {
      List<Decision> out=run.rows;
      Scene north = run.scene("1111p23p456s78s4z5z", A, C, "4z", "9s1z");
      out.add(north.capture(0, "empty/drawn-north/ankan/riichi/twins"));
      north.play("0:NUKI");
      out.add(north.capture(0, "one-event/held-north"));
      north.play("0:NUKI");
      out.add(north.capture(0, "two-nuki/replacement"));
    });
    corpus.run("kyushu", run -> {
      List<Decision> out=run.rows;
      Scene kyushu = run.scene("19m19p19s1234567z", A, C, "2p", "");
      out.add(kyushu.capture(0, "empty/kyushu"));
    });
    corpus.run("tsumo", run -> {
      List<Decision> out=run.rows;
      Scene tsumo = run.scene("123p456p789p11s33z", A, C, "1s", "");
      out.add(tsumo.capture(0, "empty/tsumo"));
    });
    corpus.run("twins", run -> {
      List<Decision> out=run.rows;
      Scene twins = run.scene("123p405p789s11z4z5z", A, C, "5p", "");
      out.add(twins.capture(0, "empty/red-and-normal-discard-twins"));
    });
    corpus.run("pon", run -> {
      List<Decision> out=run.rows;
      Scene pon = run.scene(A, "11m369p258s147p5z6z", C, "4z", "");
      pon.play("0:DAHAI(1m)");
      out.add(pon.capture(1, "response/pon/multiple-discards"));
      pon.play("1:PON(1m)");
      out.add(pon.capture(1, "post-call-discard"));
    });
    corpus.run("nuki-ron", run -> {
      List<Decision> out=run.rows;
      Scene nukiRon = run.scene("19m258p369s147s5z6z", "123p456p789s11z44z",
          "19m369p258s147s3z7z", "9p2z8p4z", "5s");
      nukiRon.play("0:DAHAI_TSUMOGIRI(9p)");
      nukiRon.play("1:RIICHI_TSUMOGIRI(S)");
      nukiRon.play("2:DAHAI_TSUMOGIRI(8p)");
      out.add(nukiRon.capture(0, "drawn-north/riichi-opponent"));
      nukiRon.play("0:NUKI");
      out.add(nukiRon.capture(1, "nuki-response/ron/pass"));
    });
    corpus.run("kakan", run -> {
      List<Decision> out=run.rows;
      Scene kakan = run.scene("22p19m58s9p123456z", C, "34p111s789s456p99s",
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
    });
  }

  static final class Scene {
    final Engine engine = new Engine(TENHOU_3P);
    final RuleWorkspace ws = new RuleWorkspace(TENHOU_3P);
    final RoundStart start;
    final Corpus3P.Case owner;
    final String name;
    final Map<String,Object> recipe=new LinkedHashMap<>();
    final List<Map<String,Object>> trace=new ArrayList<>();
    Map<String,Object> before=Map.of();
    List<String> requested=List.of();
    String wanted;
    int wantedSeat=-1,step=0,liveDraws=0,replacementDraws=0;
    boolean ready;
    Boundary boundary;
    Scene(String h0, String h1, String h2, String draws, String rinshan) {
      this(h0, h1, h2, draws, rinshan, RoundStart.first(TENHOU_3P));
    }
    Scene(String h0, String h1, String h2, String draws, String rinshan, RoundStart start) {
      this(h0,h1,h2,draws,rinshan,start,Face.M9);
    }
    Scene(String h0, String h1, String h2, String draws, String rinshan, RoundStart start, Face indicator) {
      this(h0,h1,h2,draws,rinshan,start,indicator,null);
    }
    Scene(String h0, String h1, String h2, String draws, String rinshan, RoundStart start, Face indicator, Corpus3P.Case owner) {
      this.start=start;
      this.owner=owner;
      name=owner==null?"unregistered":owner.name;
      if(owner!=null)owner.scene=this;
      recipe.put("hands",List.of(h0,h1,h2));recipe.put("live",draws);recipe.put("replacements",rinshan);
      recipe.put("round",start.round());recipe.put("honba",start.honba());recipe.put("scores",start.scores());
      recipe.put("kyotaku",start.kyotaku());recipe.put("indicator",indicator.mjai());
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
      ready=true;
      countDraw();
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
      return new Decision(new Observation(TENHOU_3P).bind(words, 0), legal, origin, indicatorReds, name, step);
    }
    void play(String... picks) {
      begin(List.of(picks));
      if (boundary != Boundary.DECISIONS) throw new IllegalStateException("no pending decision");
      Decisions decisions = engine.decisions();
      for(String pick:picks) {
        int seat=Integer.parseInt(pick.substring(0,pick.indexOf(':')));
        if(decisions.slotOf(seat)<0)refuse(seat,pick.substring(pick.indexOf(':')+1));
      }
      int[] choices = new int[decisions.size()];
      for (int slot = 0; slot < choices.length; slot++) {
        String name = "PASS";
        for (String pick : picks) if (pick.startsWith(decisions.seat(slot) + ":")) name = pick.substring(2);
        choices[slot] = -1;
        for (int a = 0; a < decisions.legalCount(slot); a++) {
          if (Action.of(decisions.legal(slot, a)).toString().equals(name)) choices[slot] = a;
        }
        if (choices[slot] < 0) refuse(decisions.seat(slot),name);
      }
      commit(choices);
    }
    void choose(int seat, int code) {
      begin(List.of(seat+":"+Action.of(code)));
      if(boundary!=Boundary.DECISIONS)throw new IllegalStateException("no pending decision");
      Decisions d=engine.decisions();int[] picks=new int[d.size()];
      if(d.slotOf(seat)<0)refuse(seat,Action.of(code).toString());
      for(int slot=0;slot<d.size();slot++) {
        int wanted=d.seat(slot)==seat ? code:Action.code(Action.Type.PASS);
        picks[slot]=-1;
        for(int a=0;a<d.legalCount(slot);a++)if(d.legal(slot,a)==wanted)picks[slot]=a;
        if(picks[slot]<0)refuse(d.seat(slot),Action.of(wanted).toString());
      }
      commit(picks);
    }
    void passResponses() {
      while(boundary==Boundary.DECISIONS && engine.decisions().kind(0)!=EngineDecisionKind.TURN &&
          engine.decisions().kind(0)!=EngineDecisionKind.POST_CALL_DAHAI)play();
    }
    void begin(List<String> choices) {
      step++;wanted=null;wantedSeat=-1;requested=choices;before=snapshot();
    }
    void refuse(int seat,String choice) {
      wantedSeat=seat;wanted=choice;
      throw new ChoiceRefused("scene "+name+" step "+step+": refused "+choice+" seat "+seat);
    }
    void commit(int[] choices) {
      Decisions d=engine.decisions();List<Object> selected=new ArrayList<>();
      for(int slot=0;slot<d.size();slot++)selected.add(Map.of("seat",d.seat(slot),"kind",d.kind(slot).name(),
          "action",Action.of(d.legal(slot,choices[slot])).toString()));
      boundary=engine.commit(choices,ws);
      countDraw();
      trace.add(Map.of("step_index",step,"requested",requested,"selected",selected,
          "offered_decisions",before.get("offered_decisions"),"after_boundary",boundary.name()));
    }
    void countDraw() {
      // A commit advances to at most one new draw. Response windows draw nothing.
      SeatView v=engine.view(0);
      int consumed=TENHOU_3P.liveWall()-v.liveLeft();
      if(consumed==liveDraws+replacementDraws)return;
      if(consumed!=liveDraws+replacementDraws+1)throw new IllegalStateException("unexpected wall advance");
      if(engine.view(v.current()).last().rinshan())replacementDraws++;else liveDraws++;
    }
    Map<String,Object> snapshot() {
      Map<String,Object> result=new LinkedHashMap<>();
      result.put("scene",name);result.put("step_index",step);result.put("boundary",boundary==null?"SETUP":boundary.name());
      result.put("recipe",recipe);
      if(!ready)return result;
      List<Object> offered=new ArrayList<>(),states=new ArrayList<>();
      Decisions d=boundary==Boundary.DECISIONS?engine.decisions():null;
      if(d!=null)for(int slot=0;slot<d.size();slot++) {
        List<Object> legal=new ArrayList<>();
        for(int a=0;a<d.legalCount(slot);a++)legal.add(Map.of("index",a,"code",d.legal(slot,a),"action",Action.of(d.legal(slot,a)).toString()));
        offered.add(Map.of("seat",d.seat(slot),"kind",d.kind(slot).name(),"legal_actions",legal));
      }
      result.put("offered_decisions",offered);
      int actor=engine.view(0).current(),kans=0,north=0;
      for(int seat=0;seat<3;seat++) {
        SeatView v=engine.view(seat);Map<String,Object> state=new LinkedHashMap<>();
        int[] counts=new int[34];List<Object> physical=new ArrayList<>(),melds=new ArrayList<>();
        for(int tile=0;tile<34;tile++)counts[tile]=v.count(tile);
        for(int id=0;id<Tiles.PHYSICAL_IDS;id++)if(TENHOU_3P.tiles().contains(id)&&v.holds(id))
          physical.add(Map.of("id",id,"face",Face.of(Tiles.kind(id),TENHOU_3P.tiles().red(id)).mjai()));
        for(int m=0;m<v.meldCount(seat);m++) {
          Meld meld=Meld.of(v.meld(seat,m));if(meld.type().kan())kans++;
          melds.add(Map.of("id",meld.id(),"kind",meld.type().name(),"base",meld.base(),"called",meld.called(),
              "source",meld.source().name(),"aka",meld.aka().name()));
        }
        north+=v.nuki(seat);
        TurnEvent e=v.last();Map<String,Object> last=new LinkedHashMap<>();
        last.put("kind",e.kind().name());last.put("seat",e.seat());last.put("tile",e.tile());last.put("red",e.red());
        last.put("rinshan",e.rinshan());last.put("kan_kind",e.kanKind()==null?null:e.kanKind().name());last.put("dora_pending",e.doraPending());
        state.put("seat",seat);state.put("hand",counts);state.put("physical_hand",physical);state.put("melds",melds);
        state.put("last_event",last);state.put("live_left",v.liveLeft());state.put("nuki",v.nuki(seat));
        state.put("riichi",v.riichi(seat).name());state.put("missed_win_furiten",v.furiten());
        state.put("waits",tileNames(v.waits()));state.put("river_kinds",tileNames(v.riverKinds(seat)));
        state.put("river_furiten",(v.waits()&v.riverKinds(seat))!=0);
        state.put("indicators",v.indicatorCount());state.put("public_events",v.events().size());
        state.put("decision_kind",d!=null&&d.slotOf(seat)>=0?d.kind(d.slotOf(seat)).name():"ABSENT");
        states.add(state);
        if(seat==actor)result.put("actor_state",state);
      }
      result.put("acting_seat",actor);result.put("seats",states);
      result.put("wall_counters",Map.of("live_left",engine.view(actor).liveLeft(),"live_draws",liveDraws,
          "replacement_draws",replacementDraws,"replacements_left",TENHOU_3P.rinshanTiles()-replacementDraws,
          "declared_kans",kans,"extracted_north",north,"revealed_indicators",engine.view(actor).indicatorCount()));
      return result;
    }
    static List<String> tileNames(long mask) {
      List<String> names=new ArrayList<>();
      for(int t=0;t<34;t++)if((mask&(1L<<t))!=0)names.add(Face.of(t,false).mjai());
      return names;
    }
  }

  static final class ChoiceRefused extends IllegalStateException {
    ChoiceRefused(String message) {super(message);}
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
