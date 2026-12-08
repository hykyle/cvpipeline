

``` mermaid
graph TD;
    M1[ModelPool-1] --> R1[result_q-1];
    M2[ModelPool-2] --> R2[result_q-2];

    R1 --> D[GlobalResultDispatcher];
    R2 --> D;

    D --> QA[reply_q-A];
    D --> QB[reply_q-B];

    QA --> WA[StreamWorker A];
    QB --> WB[StreamWorker B];
```

``` mermaid
graph TD;
    SW[StreamWorker<br/>per camera] --> FC[FrameContext<br/>单帧上下文];
    FC --> ST[submit_task<br/>按work_id发到指定模型];
    ST --> MP[ModelPool<br/>模型副本线程池];
    MP --> RQ[result_q<br/>模型输出队列];
    RQ --> D[GlobalResultDispatcher<br/>按 work_id 路由];
    D --> RPQ[reply_q<br/>当前相机专属返回队列];
    RPQ --> SW;
```

