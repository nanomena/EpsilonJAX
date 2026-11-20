// SPDX-License-Identifier: GPL-3.0-only
package com.epsilon.prism.model;

import com.epsilon.agent.observe.Observation;
import com.epsilon.agent.observe.ObservationSchema.LastEvent;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.score.RiichiState;
import java.util.*;

/** Coverage assertions use engine facts, in addition to recipe names. */
final class StateCoverage3P {
  static boolean has(Observation o,Action.Type type) {
    for(int i=0;i<o.legalActions();i++)if(o.action(i).type()==type)return true;
    return false;
  }
  static void require(boolean value,String scene) {
    if(!value)throw new IllegalStateException("stratum not reached: "+scene);
  }
  static void verifyRows(List<Constructed3P.Decision> rows) {
    for(var row:rows) {
      Observation o=row.observation();String n=row.origin();
      if(n.equals("one-event/held-north"))require(has(o,Action.Type.NUKI)&&o.lastEventTile()!=30&&o.nuki(0)==1,n);
      if(n.startsWith("two-north-rons/seat"))require(o.lastEvent()==LastEvent.NUKI&&has(o,Action.Type.RON_AGARI),n);
      if(n.equals("ippatsu/north-ron-before-pass"))require(o.ippatsu(0)&&o.lastEvent()==LastEvent.NUKI,n);
      if(n.equals("ippatsu/replacement-after-pass"))require(!o.ippatsu(1)&&o.lastEventRinshan(),n);
      if(n.equals("riichi/drawn-north/decline-tsumo"))require(o.riichi(0)!=RiichiState.NONE&&o.drawnTile()==30&&has(o,Action.Type.NUKI)&&has(o,Action.Type.TSUMO_AGARI),n);
      if(n.equals("riichi/kita-persistent-furiten"))require(o.furitenTemporary()&&o.nuki(0)==1,n);
      if(n.equals("north-bonus/extracted-indicator-dora"))require(o.indicatorTile(0)==29&&o.nuki(0)==1&&o.handCount(30)==2,n);
      if(n.startsWith("pending-dora/")&&!n.contains("revealed"))require(o.deferredDora()&&o.indicators()==1,n);
      if(n.equals("pending-dora/revealed-before-replacement"))require(!o.deferredDora()&&o.indicators()==2,n);
      if(n.equals("eight-replacements/kan-4"))require(o.nuki(0)==4&&o.indicators()==5&&o.remainingWall()==46,n);
      if(n.startsWith("fifth-copy-north/"))require(o.nuki(0)==3&&o.handCount(30)==1&&has(o,Action.Type.RIICHI_DAHAI),n);
      if(n.equals("near-haitei/riichi-on-replacement"))require(o.remainingWall()==5&&o.lastEventRinshan()&&has(o,Action.Type.RIICHI_DAHAI),n);
      if(n.startsWith("pao/")) {
        Action.Type win=n.contains("-split-ron-")?Action.Type.RON_AGARI:Action.Type.TSUMO_AGARI;
        boolean pao=false;
        for(int i=0;i<o.legalActions();i++)if(o.action(i).type()==win)pao=o.winPao(o.winOf(i));
        require(pao,n);
      }
      if(n.equals("pon/red-and-plain-consumption")) {
        int pon=0;for(int i=0;i<o.legalActions();i++)if(o.action(i).type()==Action.Type.PON)pon++;
        require(pon==2,n);
      }
      if(n.equals("daiminkan/response"))require(has(o,Action.Type.DAIMINKAN),n);
      if(n.equals("daiminkan/pending-kita"))require(o.deferredDora()&&has(o,Action.Type.NUKI),n);
      if(n.equals("daiminkan/post-kita-replacement"))require(!o.deferredDora()&&o.nuki(0)==1&&o.indicators()==2,n);
    }
  }
  static boolean complete(List<Constructed3P.Decision> rows) {
    Set<Object> roles=new HashSet<>(),kinds=new HashSet<>();
    for(var row:rows) {
      kinds.add(row.observation().decisionKind());
      for(int code:row.legal())roles.add(Export3P.FORMAT.role(Action.of(code).type()));
    }
    return roles.size()==9&&kinds.size()==5;
  }
}
